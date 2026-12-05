"""Apple Silicon Metal GPU TSDF integration and ModelIO USDZ->GLB bridge."""
from __future__ import annotations

import json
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

_CMD_QUIT = 0
_CMD_REGISTER_FRAME = 1
_CMD_INTEGRATE_TILE = 2
_CMD_CLEAR_FRAMES = 3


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
            return {"available": bool(data.get("metal")), "device": data.get("device"), "worker": str(bin_path)}
    except (OSError, ValueError, subprocess.SubprocessError):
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


def _read_exact(stream, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise RuntimeError("Metal TSDF worker terminated unexpectedly")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class MetalTSDFClient:
    """Persistent subprocess client managing GPU frame buffers and batched tile TSDF kernels."""

    def __init__(self, worker_path: Path | str | None = None):
        bin_path = find_metal_worker(worker_path)
        if bin_path is None:
            raise RuntimeError("Metal TSDF binary not found; build apps/macos-tsdf")
        self._bin = bin_path
        self._proc = None
        self._registered: set[int] = set()

    def __enter__(self) -> "MetalTSDFClient":
        self._proc = subprocess.Popen(
            [str(self._bin), "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        return self

    def __exit__(self, *_exc) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin:
                self._proc.stdin.write(struct.pack("<I", _CMD_QUIT))
                self._proc.stdin.flush()
            self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()
        finally:
            self._proc = None
            self._registered.clear()

    def register_frame(self, frame_id: int, depth: np.ndarray, confidence: np.ndarray) -> None:
        if frame_id in self._registered:
            return
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        d = np.ascontiguousarray(depth, dtype="<f4")
        c = np.ascontiguousarray(confidence, dtype="u1")
        if d.ndim != 2 or c.shape != d.shape:
            raise ValueError("Invalid raster dimensions for Metal registration")
        h, w = d.shape
        hdr = struct.pack("<IIII", _CMD_REGISTER_FRAME, frame_id, w, h)
        self._proc.stdin.write(hdr)
        self._proc.stdin.write(d.tobytes())
        self._proc.stdin.write(c.tobytes())
        self._proc.stdin.flush()
        ack = _read_exact(self._proc.stdout, 1)
        if ack != b"\x01":
            raise RuntimeError("Invalid ACK from Metal TSDF worker")
        self._registered.add(frame_id)

    def integrate_into_volume(
        self,
        vol: Volume,
        view_specs: list[tuple[int, np.ndarray, np.ndarray, int, int, int, int]],
        min_confidence: int = 2,
    ) -> None:
        """Integrate all visible views on GPU and populate `vol.values` & `vol.weights`."""
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        nx, ny, nz = vol.shape
        tile_origin = np.asarray(vol.lower, dtype=np.float64)
        voxel = float(vol.voxel)

        payload_chunks = [
            struct.pack(
                "<IIIIfiII",
                _CMD_INTEGRATE_TILE,
                nx,
                ny,
                nz,
                float(vol.trunc),
                int(min_confidence),
                len(view_specs),
                0,
            )
        ]
        for frame_id, K, T_cam, w_rgb, h_rgb, w_d, h_d in view_specs:
            P = projection(K, T_cam)
            P_vox = np.empty((3, 4), dtype=np.float64)
            P_vox[:, :3] = P[:, :3] * voxel
            P_vox[:, 3] = P[:, :3] @ tile_origin + P[:, 3]
            pv = np.ascontiguousarray(P_vox, dtype="<f4").ravel()
            payload_chunks.append(struct.pack("<IIIII12f", frame_id, w_rgb, h_rgb, w_d, h_d, *pv.tolist()))

        self._proc.stdin.write(b"".join(payload_chunks))
        self._proc.stdin.flush()

        total_bytes = struct.unpack("<Q", _read_exact(self._proc.stdout, 8))[0]
        expected = nx * ny * nz * 4
        if total_bytes != expected:
            raise RuntimeError(f"Metal TSDF byte mismatch: expected {expected}, got {total_bytes}")
        v_raw = _read_exact(self._proc.stdout, total_bytes)
        w_raw = _read_exact(self._proc.stdout, total_bytes)
        vol.values[:] = np.frombuffer(v_raw, dtype="<f4").reshape((nx, ny, nz))
        vol.weights[:] = np.frombuffer(w_raw, dtype="<f4").reshape((nx, ny, nz))
        vol.frames += len(view_specs)
