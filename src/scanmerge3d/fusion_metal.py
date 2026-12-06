"""Apple Silicon Metal GPU TSDF integration and ModelIO USDZ->GLB bridge."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import select
import time
import os
from pathlib import Path
import struct
import subprocess
import numpy as np

from .capture import projection
from .fusion import Volume

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_METAL_BIN = _REPO_ROOT / "apps" / "macos-tsdf" / ".build" / "release" / "scanmerge-metal-tsdf"
_DEFAULT_OC_BIN = _REPO_ROOT / "apps" / "macos-objectcapture" / ".build" / "release" / "scanmerge-objectcapture"

def find_metal_worker(worker_path: Path | str | None = None) -> Path | None:
    cand = worker_path or os.environ.get("SCANMERGE_METAL_WORKER")
    if cand:
        p = Path(cand).expanduser().resolve()
        return p if p.is_file() and os.access(p, os.X_OK) else None
    if _DEFAULT_METAL_BIN.is_file() and os.access(_DEFAULT_METAL_BIN, os.X_OK):
        return _DEFAULT_METAL_BIN
    return None


def find_objectcapture_worker(worker_path: Path | str | None = None) -> Path | None:
    cand = worker_path or os.environ.get("SCANMERGE_OBJECTCAPTURE_WORKER")
    if cand:
        p = Path(cand).expanduser().resolve()
        return p if p.is_file() and os.access(p, os.X_OK) else None
    if _DEFAULT_OC_BIN.is_file() and os.access(_DEFAULT_OC_BIN, os.X_OK):
        return _DEFAULT_OC_BIN
    return None


def metal_capability(worker_path: Path | str | None = None) -> dict:
    bin_path = find_metal_worker(worker_path)
    if bin_path is None:
        return {"available": False, "device": None, "worker": None}
    try:
        proc = subprocess.run([str(bin_path), "--check"], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0:
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            return {**data, "available": bool(data.get("metal") and data.get("protocol") == 2), "worker": str(bin_path)}
    except (OSError, ValueError, IndexError, AttributeError, subprocess.SubprocessError):
        pass
    return {"available": False, "device": None, "worker": str(bin_path)}


def usdz_to_glb(usdz_path: Path, output_glb: Path, worker_path: Path | str | None = None) -> Path:
    bin_path = find_metal_worker(worker_path)
    if bin_path is None:
        raise RuntimeError("Native macOS ModelIO/Metal binary scanmerge-metal-tsdf is not built")
    usdz_path = Path(usdz_path).resolve()
    output_glb = Path(output_glb).resolve()
    output_glb.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(bin_path), "--usdz-to-glb", str(usdz_path), str(output_glb)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"USDZ->GLB conversion failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return output_glb


class MetalError(RuntimeError):
    """The worker or negotiated working set cannot complete this attempt."""


class MetalBudgetError(MetalError):
    """One tile workspace or one raster cannot fit, even in a one-view batch."""


POLICIES = ("Automatic", "Conservative", "Balanced", "Performance", "Custom")
_MIB = 1 << 20
_STATUS = struct.Struct("<IIQQQ")


@dataclass(frozen=True)
class MetalSettings:
    policy: str = "Automatic"
    budget_mib: float | None = None
    timeout_s: float = 30.0

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"Unknown Metal policy {self.policy!r}")
        if self.policy == "Custom":
            if self.budget_mib is None or not math.isfinite(self.budget_mib) or not 0 < self.budget_mib <= 2048:
                raise ValueError("Custom requires a Metal budget in (0, 2048] MiB")
        elif self.budget_mib is not None:
            raise ValueError("Only Custom accepts a Metal budget")
        if not math.isfinite(self.timeout_s) or not 0 < self.timeout_s <= 600:
            raise ValueError("Metal request timeout must be in (0, 600] seconds")


def _working_limit(settings, caps, pressure):
    # Keep substantial headroom for CPU extraction and other unified-memory users.
    recommended = caps["recommended_working_set"]
    ram = caps["physical_memory"]
    hard = min(2048 * _MIB, recommended // 4, ram // 8)
    profile = settings.policy
    if profile == "Automatic":
        profile = "Balanced" if ram >= 12 * 1024 * _MIB and recommended >= 6 * 1024 * _MIB else "Conservative"
    target = int(settings.budget_mib * _MIB) if profile == "Custom" else {
        "Conservative": min(hard // 4, 128 * _MIB),
        "Balanced": min(hard // 2, 384 * _MIB),
        "Performance": min(hard, 1024 * _MIB),
    }[profile]
    # kernel pressure level: normal=1, warning=2, critical=4. Unknown is conservative.
    return min(target, hard) // (1 if pressure == 1 else 8 if pressure == 4 else 2)


class MetalTSDFClient:
    """Single-owner, synchronous v2 worker. No IDs survive a broken connection."""

    def __init__(self, worker_path=None, settings=None):
        self._bin = find_metal_worker(worker_path)
        if self._bin is None:
            raise MetalError("Metal TSDF binary not found; build apps/macos-tsdf")
        self.settings = settings or MetalSettings()
        self._proc = None
        self._registered = OrderedDict()  # ID -> page-rounded MTLBuffer length
        self.caps = {}
        self.stats = dict(hits=0, misses=0, evictions=0, registrations=0, batches=0,
                          peak_frames=0, peak_frame_bytes=0, peak_workspace_bytes=0,
                          peak_resource_bytes=0, peak_device_allocated_bytes=0)

    def __enter__(self):
        if self._proc is not None:
            raise RuntimeError("Metal client is already open")
        try:
            self._proc = subprocess.Popen([str(self._bin), "--server-v2"], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, bufsize=0)
            for pipe in (self._proc.stdin, self._proc.stdout):
                os.set_blocking(pipe.fileno(), False)
            with self._request():
                length, = struct.unpack("<I", self._read(4))
                if not 0 < length <= 4096:
                    raise MetalError("Invalid Metal negotiation header")
                try:
                    caps = json.loads(self._read(length))
                    if (caps["protocol"] != 2 or not caps["metal"] or caps["max_views"] != 64
                        or any(type(caps[k]) is not int or caps[k] <= 0 for k in
                               ("physical_memory", "recommended_working_set", "page_bytes", "max_buffer_length"))
                        or type(caps["pressure"]) is not int):
                        raise ValueError()
                except (KeyError, ValueError, TypeError) as exc:
                    raise MetalError("Incompatible Metal worker capabilities (requires v2)") from exc
                self.caps = caps
            self.pressure = caps["pressure"]
            self.limit = _working_limit(self.settings, caps, self.pressure)
            self.resident = self.workspace = 0
            self._begin((0, 0, 0), self.limit)
            return self
        except BaseException as exc:
            self.close()
            if isinstance(exc, OSError):
                raise MetalError(f"Could not start Metal worker: {exc}") from exc
            raise

    def close(self):
        proc, self._proc = self._proc, None
        self._registered.clear()
        if proc is not None:
            try:
                # The worker is dedicated to this client. Never block writing QUIT to a wedged pipe.
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=3)
            finally:
                proc.stdin.close()
                proc.stdout.close()

    def __exit__(self, *_exc):
        self.close()

    @contextmanager
    def _request(self):
        if self._proc is None:
            raise MetalError("Metal worker session is closed")
        self._deadline = time.monotonic() + self.settings.timeout_s
        try:
            yield
        except BaseException as exc:
            self.close()  # protocol cursor and all cache entries are now invalid
            if isinstance(exc, OSError):
                raise MetalError(f"Metal IPC error: {exc}") from exc
            raise

    def _io(self, buf, writing):
        view = memoryview(buf).cast("B")
        fd = (self._proc.stdin if writing else self._proc.stdout).fileno()
        while view:
            timeout = self._deadline - time.monotonic()
            if timeout <= 0:
                raise MetalError("Metal worker request deadline exceeded")
            rd, wr, _ = select.select([] if writing else [fd], [fd] if writing else [], [], timeout)
            if not (rd or wr):
                raise MetalError("Metal worker request deadline exceeded")
            try:
                n = os.write(fd, view) if writing else os.readv(fd, [view])
            except BlockingIOError:
                continue
            if not n:
                raise MetalError("Metal worker closed the pipe")
            view = view[n:]

    def _write(self, data):
        self._io(data, True)

    def _read(self, n):
        data = bytearray(n)
        self._io(data, False)
        return data

    def _ack(self, frames, resident, workspace):
        status, n, fr, work, allocated = _STATUS.unpack(self._read(_STATUS.size))
        if (status, n, fr, work) != (1, frames, resident, workspace):
            raise MetalError("Metal cache accounting/ACK mismatch")
        for key, value in (("frames", n), ("frame_bytes", fr), ("workspace_bytes", work),
                           ("resource_bytes", fr + work), ("device_allocated_bytes", allocated)):
            self.stats["peak_" + key] = max(self.stats["peak_" + key], value)
        self.resident, self.workspace = fr, work

    def charge(self, n):
        page = self.caps["page_bytes"]
        return ((n + page - 1) // page) * page

    def _release(self, ids):
        if not ids:
            return
        cost = sum(self._registered[i] for i in ids)
        with self._request():
            self._write(struct.pack(f"<II{len(ids)}I", 5, len(ids), *ids))
            self._ack(len(self._registered) - len(ids), self.resident - cost, self.workspace)
        for i in ids:
            del self._registered[i]
        self.stats["evictions"] += len(ids)

    def _make_room(self, target, pinned=(), extra_frames=0):
        ids, remaining = [], self.resident
        if remaining <= target and len(self._registered) + extra_frames <= 4096:
            return
        for fid, size in self._registered.items():
            if fid in pinned:
                continue
            ids.append(fid)
            remaining -= size
            if remaining <= target and len(self._registered) - len(ids) + extra_frames <= 4096:
                break
        if remaining > target:
            raise MetalBudgetError("Metal working-set budget cannot fit the pinned input")
        self._release(ids)

    def _begin(self, shape, limit, pinned=()):
        count = math.prod(shape)
        needed = 2 * self.charge(count * 4) + self.charge(64 * 80) if count else 0
        if not 0 < limit or needed > min(limit, self.caps["max_buffer_length"]):
            raise MetalBudgetError("Metal workspace exceeds current budget")
        self._make_room(limit - needed, pinned)
        with self._request():
            self._write(struct.pack("<IQIII", 1, limit, *shape))
            self._ack(len(self._registered), self.resident, needed)
        self.limit = limit

    def _current_limit(self):
        with self._request():
            self._write(struct.pack("<I", 7))
            self.pressure, = struct.unpack("<i", self._read(4))
        self._pressure_checked = time.monotonic()
        return _working_limit(self.settings, self.caps, self.pressure)

    def begin_tile(self, vol, pinned=()):
        self._begin(vol.shape, self._current_limit(), pinned)

    def frame_charge(self, width, height):
        if not (0 < width <= 8192 and 0 < height <= 8192):
            raise ValueError("Invalid Metal raster dimensions")
        return self.charge(5 * width * height)

    def register_batch(self, entries):
        """(id, width, height, loader) for at most 64 distinct pinned views.

        Read and transfer a single raster pair at a time; don't retain CPU copies.
        """
        wanted = {fid for fid, _, _, _ in entries}
        if len(entries) != len(wanted) or not 0 < len(entries) <= self.caps["max_views"]:
            raise ValueError("Invalid Metal registration batch")
        missing, extra = [], 0
        for fid, w, h, load in entries:
            size = self.frame_charge(w, h)
            if size > self.caps["max_buffer_length"]:
                raise MetalBudgetError("Metal frame exceeds max buffer length")
            if fid not in self._registered:
                missing.append((fid, w, h, size, load))
                extra += size
        self._make_room(self.limit - self.workspace - extra, wanted, len(missing))
        if missing:
            with self._request():
                self._write(struct.pack("<II", 4, len(missing)))
                for fid, w, h, size, load in missing:
                    depth, conf = load()
                    d = np.ascontiguousarray(depth, dtype="<f4")
                    c = np.ascontiguousarray(conf, dtype="u1")
                    if d.shape != (h, w) or c.shape != (h, w):
                        raise ValueError("Invalid raster dimensions for Metal registration")
                    self._write(struct.pack("<III", fid, w, h))
                    self._write(d)
                    self._write(c)
                    del d, c, depth, conf
                self._ack(len(self._registered) + len(missing), self.resident + extra, self.workspace)
            self._registered.update((fid, size) for fid, _, _, size, _ in missing)
            self.stats["registrations"] += 1
        self.stats["misses"] += len(missing)
        self.stats["hits"] += len(entries) - len(missing)
        for fid, _, _, _ in entries:
            self._registered.move_to_end(fid)

    def register_frame(self, frame_id, depth, confidence):
        h, w = depth.shape
        self.register_batch([(frame_id, w, h, lambda: (depth, confidence))])

    def accumulate(self, vol, views, min_confidence):
        if not 0 < len(views) <= self.caps["max_views"] or min_confidence not in (0, 1, 2):
            raise ValueError("Invalid Metal integration batch")
        if time.monotonic() - self._pressure_checked >= 1 and self._current_limit() < self.limit:
            raise MetalError("Metal memory pressure increased; restart tile with reduced budget")
        payload = bytearray(struct.pack("<IfiI", 2, vol.trunc, min_confidence, len(views)))
        for fid, K, T, w, h, wd, hd in views:
            if fid not in self._registered:
                raise MetalError("Metal integration referenced an evicted frame")
            P = projection(K, T)
            Pv = np.empty((3, 4), dtype=np.float64)
            Pv[:, :3] = P[:, :3] * vol.voxel
            Pv[:, 3] = P[:, :3] @ vol.lower + P[:, 3]
            payload.extend(struct.pack("<IIIII12f", fid, w, h, wd, hd, *Pv.ravel()))
        with self._request():
            self._write(payload)
            self._ack(len(self._registered), self.resident, self.workspace)
        self.stats["batches"] += 1

    def finish_tile(self, vol, count):
        with self._request():
            self._write(struct.pack("<I", 6))
            n, = struct.unpack("<Q", self._read(8))
            if n != vol.values.nbytes:
                raise MetalError("Metal output byte count mismatch")
            self._io(vol.values, False)
            self._io(vol.weights, False)
        vol.frames += count

    def integrate_into_volume(self, vol, view_specs, min_confidence=2):
        """Integrate views from already resident IDs. Large tiled jobs use lazy register_batch."""
        self.begin_tile(vol, {v[0] for v in view_specs})
        for i in range(0, len(view_specs), self.caps["max_views"]):
            self.accumulate(vol, view_specs[i:i + self.caps["max_views"]], min_confidence)
        if view_specs:
            self.finish_tile(vol, len(view_specs))

    def telemetry(self):
        return {**self.stats, "protocol": 2, "device": self.caps["device"],
                "pressure": self.pressure, "effective_budget_bytes": self.limit,
                "recommended_working_set": self.caps["recommended_working_set"],
                "physical_memory": self.caps["physical_memory"]}
