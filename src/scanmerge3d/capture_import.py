"""Batch, drag-and-drop, and watched-directory .scanmerge import with duplicate and incomplete checks (Phase 10)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from threading import Lock
from uuid import UUID, uuid4

from .layout import frame_directories


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_session_id(raw_id: object) -> str:
    s = str(raw_id or "").strip()
    if not s:
        raise ValueError("Missing session_id")
    try:
        return str(UUID(s)).lower()
    except ValueError:
        return s


def inspect_capture_package(package_dir: Path, existing_session_ids: dict[str, str] | None = None) -> dict:
    """Inspect a candidate .scanmerge directory without modifying source files."""
    pkg = Path(package_dir).resolve()
    if not pkg.exists() or pkg.is_symlink() or not pkg.is_dir():
        return {
            "path": str(pkg),
            "name": pkg.name,
            "status": "invalid",
            "reason": "Path is not a readable non-symlink directory",
        }
    if not pkg.name.endswith(".scanmerge"):
        return {
            "path": str(pkg),
            "name": pkg.name,
            "status": "invalid",
            "reason": "Expected .scanmerge capture package directory",
        }

    manifest_path = pkg / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return {
            "path": str(pkg),
            "name": pkg.name,
            "status": "incomplete",
            "reason": "Missing manifest.json",
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        session_id = _normalize_session_id(manifest.get("session_id"))
        state = str(manifest.get("state") or "")
    except (ValueError, OSError, TypeError) as exc:
        return {
            "path": str(pkg),
            "name": pkg.name,
            "status": "corrupt",
            "reason": f"Unreadable manifest.json: {exc}",
        }

    if state != "complete":
        return {
            "path": str(pkg),
            "name": pkg.name,
            "session_id": session_id,
            "status": "incomplete",
            "reason": f"Capture state is {state!r}, expected 'complete'",
        }

    try:
        frames = frame_directories(pkg, manifest)
    except (ValueError, OSError) as exc:
        return {
            "path": str(pkg),
            "name": pkg.name,
            "session_id": session_id,
            "status": "incomplete",
            "reason": f"Frame enumeration failed: {exc}",
        }

    if not frames:
        return {
            "path": str(pkg),
            "name": pkg.name,
            "session_id": session_id,
            "status": "incomplete",
            "reason": "Capture contains zero committed frames",
        }

    total_bytes = manifest_path.stat().st_size
    file_hashes: dict[str, tuple[int, str]] = {"manifest.json": (manifest_path.stat().st_size, _sha256_file(manifest_path))}

    for fdir in frames:
        if fdir.is_symlink():
            return {"path": str(pkg), "name": pkg.name, "session_id": session_id, "status": "corrupt", "reason": "Symlink frame"}
        for req_name in ("frame.json", "rgb.jpg"):
            fp = fdir / req_name
            if not fp.is_file() or fp.is_symlink() or fp.stat().st_size == 0:
                return {
                    "path": str(pkg),
                    "name": pkg.name,
                    "session_id": session_id,
                    "status": "incomplete",
                    "reason": f"Missing or empty {fdir.name}/{req_name}",
                }
            rel = fp.relative_to(pkg).as_posix()
            sz = fp.stat().st_size
            total_bytes += sz
            file_hashes[rel] = (sz, _sha256_file(fp))

        try:
            fmeta = json.loads((fdir / "frame.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {"path": str(pkg), "name": pkg.name, "session_id": session_id, "status": "corrupt", "reason": str(exc)}
        for k, fname in (("depth", "depth.f32le"), ("confidence", "confidence.u8")):
            if fmeta.get(k) is not None:
                dp = fdir / fname
                if not dp.is_file() or dp.is_symlink() or dp.stat().st_size == 0:
                    return {
                        "path": str(pkg),
                        "name": pkg.name,
                        "session_id": session_id,
                        "status": "incomplete",
                        "reason": f"Missing {fdir.name}/{fname}",
                    }
                rel = dp.relative_to(pkg).as_posix()
                sz = dp.stat().st_size
                total_bytes += sz
                file_hashes[rel] = (sz, _sha256_file(dp))

        ap = fdir / "apriltags.json"
        if ap.is_file() and not ap.is_symlink():
            rel = ap.relative_to(pkg).as_posix()
            file_hashes[rel] = (ap.stat().st_size, _sha256_file(ap))
            total_bytes += ap.stat().st_size

    if existing_session_ids and session_id in existing_session_ids:
        return {
            "path": str(pkg),
            "name": pkg.name,
            "session_id": session_id,
            "status": "duplicate",
            "existing_capture": existing_session_ids[session_id],
            "reason": f"Session UUID already imported as {existing_session_ids[session_id]}",
        }

    return {
        "path": str(pkg),
        "name": pkg.name,
        "session_id": session_id,
        "frames": len(frames),
        "total_bytes": int(total_bytes),
        "status": "valid",
        "file_hashes": file_hashes,
    }


class CaptureImportManager:
    """Verified batch, drag-and-drop, and watched-directory importer into workspace/captures."""

    def __init__(self, workspace: Path):
        self.workspace = Path(workspace).resolve()
        self.captures_dir = self.workspace / "captures"
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.workspace / "results" / "import_watched.json"
        self._lock = Lock()

    def _existing_sessions(self) -> dict[str, str]:
        known: dict[str, str] = {}
        for p in sorted(self.captures_dir.glob("*.scanmerge")):
            if p.is_symlink() or not p.is_dir():
                continue
            mp = p / "manifest.json"
            if not mp.is_file():
                continue
            try:
                sid = _normalize_session_id(json.loads(mp.read_text()).get("session_id"))
                known[sid] = p.name
            except (ValueError, OSError):
                continue
        return known

    def list_watched_dirs(self) -> list[str]:
        if not self.config_path.is_file():
            return []
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            return [str(x) for x in data.get("watched_dirs", []) if isinstance(x, str)]
        except (ValueError, OSError):
            return []

    def set_watched_dirs(self, dirs: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen = set()
        for raw in dirs:
            p = Path(str(raw)).expanduser().resolve()
            if not p.is_dir() or p.is_symlink():
                raise ValueError(f"Watched import path is not a valid directory: {raw}")
            if p == self.captures_dir or self.captures_dir in p.parents:
                raise ValueError("Do not watch workspace captures directory itself")
            sp = str(p)
            if sp not in seen:
                seen.add(sp)
                cleaned.append(sp)
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps({"watched_dirs": cleaned}, indent=2))
        return cleaned

    def inspect_paths(self, paths: list[str | Path]) -> list[dict]:
        known = self._existing_sessions()
        reports = []
        for raw in paths:
            rep = inspect_capture_package(Path(raw), existing_session_ids=known)
            rep.pop("file_hashes", None)
            reports.append(rep)
        return reports

    def batch_import(self, paths: list[str | Path]) -> dict:
        """Verify checksums and atomically import complete, non-duplicate .scanmerge folders."""
        with self._lock:
            known = self._existing_sessions()
            imported: list[dict] = []
            duplicates: list[dict] = []
            incomplete: list[dict] = []
            errors: list[dict] = []

            for raw in paths:
                pkg = Path(raw).resolve()
                rep = inspect_capture_package(pkg, existing_session_ids=known)
                st = rep["status"]
                if st == "duplicate":
                    duplicates.append(rep)
                    continue
                if st == "incomplete":
                    incomplete.append(rep)
                    continue
                if st != "valid":
                    errors.append(rep)
                    continue

                dest_name = pkg.name
                dest = self.captures_dir / dest_name
                if dest.exists():
                    dest_name = f"{pkg.stem}-{rep['session_id'][:8]}.scanmerge"
                    dest = self.captures_dir / dest_name

                stage = self.captures_dir / f".import-{uuid4().hex}"
                try:
                    shutil.copytree(pkg, stage, symlinks=False)
                    # Verify every copied regular file checksum against source snapshot
                    for rel, (sz, digest) in rep["file_hashes"].items():
                        copied = stage / rel
                        if not copied.is_file() or copied.stat().st_size != sz or _sha256_file(copied) != digest:
                            raise ValueError(f"Checksum mismatch after copy for {rel}")
                    os.replace(stage, dest)
                    known[rep["session_id"]] = dest_name
                    imported.append({
                        "session_id": rep["session_id"],
                        "imported_as": dest_name,
                        "frames": rep["frames"],
                        "total_bytes": rep["total_bytes"],
                        "source_path": str(pkg),
                    })
                except Exception as exc:
                    shutil.rmtree(stage, ignore_errors=True)
                    errors.append({"path": str(pkg), "status": "error", "reason": str(exc)})

            return {
                "imported": imported,
                "duplicates": duplicates,
                "incomplete": incomplete,
                "errors": errors,
            }

    def scan_watched_directories(self) -> dict:
        """Scan all configured watched directories for .scanmerge packages and batch-import valid ones."""
        cands: list[Path] = []
        for raw_dir in self.list_watched_dirs():
            d = Path(raw_dir)
            if not d.is_dir() or d.is_symlink():
                continue
            for p in sorted(d.glob("*.scanmerge")):
                if p.is_dir() and not p.is_symlink():
                    cands.append(p)
        res = self.batch_import(cands)
        res["watched_dirs"] = self.list_watched_dirs()
        res["candidates_scanned"] = len(cands)
        return res
