"""Real host, GPU/Metal, storage, and pipeline diagnostics for ScanMerge Studio (Phase 8.2).

Never fabricates or simulates metrics; unavailable telemetry is explicitly reported as None.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess

from .fusion_metal import metal_capability
from .uv_texture import evaluate_metal_texturing


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fp = Path(root) / fname
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                continue
    return total


def _process_rss_bytes() -> int | None:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True, timeout=2.0).strip()
        if out:
            return int(out) * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru) if platform.system() == "Darwin" else int(ru) * 1024
    except (OSError, ValueError):
        return None


def _process_cpu_percent() -> float | None:
    try:
        out = subprocess.check_output(["ps", "-o", "%cpu=", "-p", str(os.getpid())], text=True, timeout=2.0).strip()
        if out:
            return float(out.replace(",", "."))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def _system_memory_pressure() -> dict:
    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=2.0)
            txt = (proc.stdout or proc.stderr or "").strip()
            free_pct = None
            for line in txt.splitlines():
                if "free percentage:" in line.lower():
                    num = "".join(ch for ch in line.split(":", 1)[1] if ch.isdigit() or ch == ".")
                    if num:
                        free_pct = float(num)
            level = "unavailable"
            if free_pct is not None:
                level = "normal" if free_pct >= 30.0 else ("warning" if free_pct >= 12.0 else "critical")
            return {"status": level, "free_percentage": free_pct, "raw": txt or None}
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return {"status": "unavailable", "free_percentage": None, "raw": None}


def collect_system_diagnostics(workspace: Path, jobs: list[dict] | None = None) -> dict:
    """Collect verified host, workspace, cache, and reconstruction telemetry."""
    ws = Path(workspace).resolve()
    usage = shutil.disk_usage(ws if ws.exists() else Path.home())
    mc = metal_capability()
    tex_eval = evaluate_metal_texturing()

    try:
        load_avg = [round(float(x), 3) for x in os.getloadavg()]
    except (OSError, AttributeError):
        load_avg = None

    cache_bytes = _dir_size_bytes(ws / "tiles") + _dir_size_bytes(ws / "results")
    latest_scene_metrics = None
    metal_telemetry = None
    scenes_dir = ws / "scenes"
    if scenes_dir.is_dir():
        scene_files = sorted(scenes_dir.glob("*/scene.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for sf in scene_files[:1]:
            try:
                sc = json.loads(sf.read_text())
                tiles = sc.get("tiles", [])
                cov_tex = sum(int(t.get("colored_texels", 0)) for t in tiles)
                unobs_tex = sum(int(t.get("unobserved_texels", 0)) for t in tiles)
                miss_tex = sum(int(t.get("missing_coverage_texels", 0)) for t in tiles)
                tot_tex = cov_tex + unobs_tex
                latest_scene_metrics = {
                    "scene_name": sf.parent.name,
                    "tiles_processed": len(tiles),
                    "triangles_generated": sum(int((t.get("levels") or [{}])[0].get("triangles", 0)) for t in tiles),
                    "appearance_mode": sc.get("appearance_mode"),
                    "texture_coverage_fraction": round(cov_tex / tot_tex, 4) if tot_tex > 0 else None,
                    "missing_coverage_texels": miss_tex if sc.get("appearance_mode") == "uv" else None,
                    "cache_stats": sc.get("cache_stats"),
                }
            except (OSError, ValueError):
                pass

    tiles_dir = ws / "tiles"
    if tiles_dir.is_dir():
        tset_files = sorted(tiles_dir.glob("*/tileset.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for tf in tset_files[:1]:
            try:
                td = json.loads(tf.read_text())
                if isinstance(td.get("metal_telemetry"), dict):
                    metal_telemetry = td["metal_telemetry"]
            except (OSError, ValueError):
                pass

    latest_reg = None
    latest_job_timings = None
    latest_frames_processed = None
    if jobs:
        for j in jobs:
            if j.get("stage_timings_s") and latest_job_timings is None:
                latest_job_timings = j["stage_timings_s"]
            if j.get("network") and latest_reg is None:
                net = j["network"]
                sm = net.get("submap_metrics") or {}
                edge_vals = [float(e["global_rmse_m"]) for e in net.get("edges", []) if e.get("global_rmse_m") is not None]
                res_m = (sum(edge_vals) / len(edge_vals)) if edge_vals else None
                latest_reg = {
                    "job_id": j.get("id"),
                    "mean_edge_residual_m": round(res_m, 6) if res_m is not None else None,
                    "reprojection_rmse_px": sm.get("final_reproj_rmse_px"),
                    "icp_rmse_m": sm.get("final_icp_rmse_m"),
                }
            if j.get("frames_processed") is not None and latest_frames_processed is None:
                latest_frames_processed = j.get("frames_processed")

    metal_alloc = None
    if isinstance(metal_telemetry, dict):
        metal_alloc = metal_telemetry.get("current_resource_bytes", metal_telemetry.get("peak_resource_bytes"))

    return {
        "schema_version": 1,
        "cpu": {
            "count": os.cpu_count(),
            "load_avg_1_5_15": load_avg,
            "process_cpu_percent": _process_cpu_percent(),
        },
        "gpu": {
            "metal_available": bool(mc.get("available")),
            "metal_device": mc.get("device"),
            "gpu_utilization_percent": None,
            "gpu_utilization_status": "Unavailable without privileged powermetrics sampling on macOS",
            "metal_buffer_allocated_bytes": metal_alloc,
            "metal_worker_stats": metal_telemetry,
            "texturing_backend": tex_eval.get("active_backend"),
        },
        "memory": {
            "process_rss_bytes": _process_rss_bytes(),
            "system_memory_pressure": _system_memory_pressure(),
        },
        "storage": {
            "workspace": str(ws),
            "ssd_total_bytes": int(usage.total),
            "ssd_used_bytes": int(usage.used),
            "ssd_free_bytes": int(usage.free),
            "workspace_bytes": _dir_size_bytes(ws),
            "cache_and_results_bytes": cache_bytes,
        },
        "reconstruction": {
            "frames_processed": latest_frames_processed,
            "latest_scene": latest_scene_metrics,
            "latest_registration": latest_reg,
            "latest_stage_timings_s": latest_job_timings,
        },
    }
