"""Reproducible multi-scale synthetic benchmark & regression suite (Phase 12).

Measures real wall times, throughput, and process memory across 100..10,000+ frames
using deterministic synthetic fixtures. Synthetic benchmarks measure compute and
memory scaling only; they NEVER establish museum measurement accuracy or field
acceptance.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time
import tracemalloc

import numpy as np

from .exporters import export_scene_bundle
from .glb_tiles import write_glb
from .registration import rigid_fit, transform_points
from .sparse_tsdf import SparseVolume
from .streaming_planner import SpatialSceneStreamer


def _process_rss_bytes() -> int:
    """Return OS peak RSS in bytes (macOS reports bytes; Linux reports KiB)."""
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss if sys.platform == "darwin" else rss * 1024


def _host_environment() -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "numpy": np.__version__,
        "warning": "Synthetic scaling benchmark only; RSS is main-process resident set, not Metal VRAM allocation.",
    }


def benchmark_registration_and_sparse_tsdf(n_frames: int, *, depth_shape: tuple[int, int] = (24, 32)) -> dict:
    """Stream N synthetic calibrated depth frames through rigid alignment + SparseVolume."""
    if n_frames < 1:
        raise ValueError("n_frames must be positive")
    h, w = depth_shape
    fx = fy = 30.0
    cx, cy = w * 0.5, h * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Constant depth slab at 1.0 m in camera space, deterministic trajectory along X/Z
    depth = np.full((h, w), 1.0, dtype=np.float32)
    conf = np.full((h, w), 2, dtype=np.uint8)

    vol = SparseVolume([0.0, 0.0, 0.0], [-20, -12, -20], [20, 12, 20], voxel=0.05, truncation=0.12, block_size=8)
    src_pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dst_pts = src_pts + np.array([0.25, -0.1, 0.05], dtype=np.float64)

    tracemalloc.start()
    t0 = time.perf_counter()

    fit_err_max = 0.0
    for i in range(int(n_frames)):
        if i % 50 == 0:
            T_fit = rigid_fit(src_pts, dst_pts)
            rmse_fit = float(np.sqrt(np.mean(np.sum((transform_points(T_fit, src_pts) - dst_pts) ** 2, axis=1))))
            fit_err_max = max(fit_err_max, rmse_fit)

        angle = (i % 360) * (np.pi / 180.0)
        tx = ((i % 40) - 20) * 0.04
        tz = ((i // 40) % 40 - 20) * 0.04 + 1.5
        c_a, s_a = float(np.cos(angle)), float(np.sin(angle))
        T_cam = np.array(
            [
                [c_a, 0.0, s_a, tx],
                [0.0, 1.0, 0.0, 0.0],
                [-s_a, 0.0, c_a, tz],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        vol.integrate(depth, conf, K, T_cam, (w, h), min_confidence=2)

    wall_s = time.perf_counter() - t0
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mstats = vol.telemetry()

    return {
        "frames": int(n_frames),
        "wall_seconds": round(wall_s, 4),
        "frames_per_second": round(n_frames / max(wall_s, 1e-9), 1),
        "allocated_sparse_blocks": int(mstats["active_blocks"]),
        "sparse_memory_bytes": int(mstats["sparse_memory_bytes"]),
        "dense_equivalent_bytes": int(mstats["dense_equivalent_bytes"]),
        "python_peak_heap_bytes": int(peak_py_bytes),
        "process_peak_rss_bytes": _process_rss_bytes(),
        "synthetic_fit_rmse_m": round(fit_err_max, 9),
    }


def benchmark_streaming_and_exports(n_tiles: int = 128) -> dict:
    """Measure AABBTree frustum/SSE planning and verified multi-format export throughput."""
    tiles = []
    for i in range(n_tiles):
        x0 = (i % 16) * 2.0 - 16.0
        z0 = (i // 16) * -2.0 - 2.0
        tiles.append({
            "id": f"tile_{i:04d}",
            "bounds_m": [[x0, -1.0, z0], [x0 + 1.8, 2.5, z0 + 1.8]],
            "levels": [
                {"level": 0, "uri": f"t_{i}_0.glb", "bytes": 250_000, "geometric_error_m": 0.004},
                {"level": 1, "uri": f"t_{i}_1.glb", "bytes": 60_000, "geometric_error_m": 0.032},
                {"level": 2, "uri": f"t_{i}_2.glb", "bytes": 15_000, "geometric_error_m": 0.128},
            ],
        })
    streamer = SpatialSceneStreamer({"reference": "bench.scanmerge", "tiles": tiles})
    t0 = time.perf_counter()
    for step in range(30):
        plan = streamer.plan_frame(
            eye=[0.0, 1.2, 2.0 - step * 0.25],
            target=[0.0, 1.0, -20.0],
            memory_budget_bytes=32 * 1024 * 1024,
        )
    stream_wall_s = time.perf_counter() - t0

    # Export validation benchmark on a compact multi-triangle mesh
    with tempfile.TemporaryDirectory(prefix="sm3d-bench-") as tmp:
        tmp_p = Path(tmp)
        sc = tmp_p / "bench-scene"
        sc.mkdir(parents=True)
        # 200-triangle terrain patch
        gx, gz = np.meshgrid(np.linspace(-1.0, 1.0, 11), np.linspace(-1.0, 1.0, 11))
        verts = np.column_stack([gx.ravel(), 0.2 * np.sin(gx.ravel() * 2.0), gz.ravel()]).astype(np.float32)
        faces = []
        for r in range(10):
            for c in range(10):
                i0 = r * 11 + c
                faces.append([i0, i0 + 1, i0 + 11])
                faces.append([i0 + 1, i0 + 12, i0 + 11])
        faces_arr = np.asarray(faces, dtype=np.uint32)
        cols = np.full((len(verts), 4), 210, dtype=np.uint8)
        glb_rel = "tile-0-0-0-lod0.glb"
        write_glb(sc / glb_rel, verts, faces_arr, [0.0, 0.0, 0.0], colors=cols)
        from .tiles import sha
        scene_json = {
            "schema_version": 1,
            "format": "scanmerge-streaming-catalogue",
            "reference": "bench.scanmerge",
            "coordinates": "metric reference session, Y up",
            "source_tileset_sha256": "bench-sha",
            "tiles": [{
                "id": "t0",
                "bounds_m": [[-1.0, -0.5, -1.0], [1.0, 0.5, 1.0]],
                "levels": [{"level": 0, "uri": glb_rel, "sha256": sha(sc / glb_rel), "bytes": (sc / glb_rel).stat().st_size}],
            }],
        }
        (sc / "scene.json").write_text(json.dumps(scene_json), encoding="utf-8")

        t1 = time.perf_counter()
        exp_rep = export_scene_bundle(
            sc,
            tmp_p / "out",
            ["glb", "ply", "obj", "stl", "las", "e57", "ogc_3dtiles", "dxf_section", "ifc"],
        )
        export_wall_s = time.perf_counter() - t1

    return {
        "stream_tiles_indexed": n_tiles,
        "stream_30_frames_wall_s": round(stream_wall_s, 4),
        "last_frame_selected": len(plan["selected_assets"]),
        "export_9_formats_wall_s": round(export_wall_s, 4),
        "validated_formats": [k for k, v in exp_rep["exports"].items() if v.get("valid")],
    }


def run_benchmark_suite(
    scales: tuple[int, ...] = (100, 1000),
    output_json: Path | None = None,
) -> dict:
    """Execute reproducible Phase 12 benchmark suite across requested frame scales."""
    scale_results = [benchmark_registration_and_sparse_tsdf(int(n)) for n in scales]
    stream_export = benchmark_streaming_and_exports(n_tiles=128)
    report = {
        "schema_version": 1,
        "kind": "synthetic_scaling_benchmark",
        "is_field_validation": False,
        "environment": _host_environment(),
        "frame_scaling": scale_results,
        "streaming_and_exports": stream_export,
    }
    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
