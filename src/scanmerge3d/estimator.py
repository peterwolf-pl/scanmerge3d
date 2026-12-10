"""Calibrated pre-flight workload and resource estimator (Phase 5.4).

Does NOT invent processing times or ETAs; computes analytical voxel, tile, memory,
GPU budget, temporary scratch, texture, and output byte bounds from actual geometry.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from .layout import frame_directories
from .reconstruction_profiles import hardware_capabilities, normalize_backend_name
from .spatial_index import frustum_aabb, AABBTree


def _sample_frame_stats(captures: list[Path], frame_step: int) -> dict:
    total_frames = 0
    sampled_frames = 0
    depth_w, depth_h = 256, 192
    rgb_w, rgb_h = 1920, 1440
    for cap in captures:
        m = cap / "manifest.json"
        if not m.is_file():
            continue
        import json
        manifest = json.loads(m.read_text())
        frames = frame_directories(cap, manifest)
        total_frames += len(frames)
        stepped = frames[::max(1, int(frame_step))]
        sampled_frames += len(stepped)
        if stepped:
            fmeta = json.loads((stepped[0] / "frame.json").read_text())
            rgb_w = int(fmeta.get("rgb_width", rgb_w))
            rgb_h = int(fmeta.get("rgb_height", rgb_h))
            d = fmeta.get("depth") or {}
            depth_w = int(d.get("width", depth_w))
            depth_h = int(d.get("height", depth_h))
    return {
        "total_frames": total_frames,
        "sampled_frames": sampled_frames,
        "depth_shape": (depth_w, depth_h),
        "rgb_shape": (rgb_w, rgb_h),
    }


def estimate_reconstruction_workload(
    captures: list[Path],
    bounds,
    voxel_m: float = 0.02,
    tile_cells: int = 96,
    halo_cells: int = 4,
    frame_step: int = 1,
    atlas_size: int = 1024,
    appearance_mode: str = "uv",
    tsdf_backend: str = "auto",
    network: dict | None = None,
    operation_mode: str = "full",
    limits: dict | None = None,
) -> dict:
    """Estimate voxels, tiles, peak RAM, GPU RAM, temp disk, texture RAM, and output bytes."""
    from .tiles import index_frames, plan_tiles, visible

    b = np.asarray(bounds, dtype=float)
    if b.shape != (6,) or not np.isfinite(b).all() or np.any(b[3:] <= b[:3]):
        raise ValueError("Invalid bounds for estimation")

    backend = normalize_backend_name(tsdf_backend)
    origin, shape, tiles = plan_tiles(b, voxel_m, cells=tile_cells, halo=halo_cells)
    total_lattice_voxels = int(math.prod(int(x) for x in shape))
    tile_count = len(tiles)

    frame_stats = _sample_frame_stats([Path(c) for c in captures], frame_step)
    sampled_frames = frame_stats["sampled_frames"]

    # Determine conservative non-empty tile count via spatial AABB index against actual poses.
    non_empty_tiles = tile_count
    if captures and all((Path(c) / "manifest.json").is_file() for c in captures):
        try:
            frames, _ = index_frames([Path(c) for c in captures], network, frame_step)
            trunc = 4.0 * float(voxel_m)
            tile_aabbs = [
                (
                    origin + np.asarray(t["halo_lo"], float) * voxel_m,
                    origin + np.asarray(t["halo_hi"], float) * voxel_m,
                )
                for t in tiles
            ]
            tree = AABBTree(tile_aabbs)
            hit_tiles: set[int] = set()
            for fr in frames:
                _, m, _, _, P, w, h, _ = fr
                P_d = m.get("_P_depth", P)
                faabb = frustum_aabb(P_d, w, h, near=0.15, far=5.0 + trunc, margin=trunc)
                cands = range(len(tiles)) if faabb is None else tree.query(faabb[0], faabb[1])
                for ti in cands:
                    if ti in hit_tiles:
                        continue
                    lo, hi = tile_aabbs[ti]
                    if visible(P_d, w, h, lo, hi, trunc):
                        hit_tiles.add(ti)
            non_empty_tiles = len(hit_tiles)
        except Exception:
            non_empty_tiles = tile_count

    per_tile_halo_voxels = int((tile_cells + 2 * halo_cells + 1) ** 3)
    # Dense volume holds float32 tsdf + float32 weight (8 B/voxel); sparse integrates active ~18% of surface shell.
    if backend == "sparse":
        active_fraction = 0.20
        tsdf_working_bytes = int(per_tile_halo_voxels * 8 * active_fraction) + 2_097_152
    elif operation_mode == "texture_only":
        tsdf_working_bytes = 0
    else:
        tsdf_working_bytes = int(per_tile_halo_voxels * 8)

    # Calibrated raster cache + Python array overhead per worker.
    dw, dh = frame_stats["depth_shape"]
    rw, rh = frame_stats["rgb_shape"]
    per_frame_depth_bytes = dw * dh * 5
    per_frame_rgb_bytes = rw * rh * 3
    cached_depth_bytes = min(128, max(1, sampled_frames)) * per_frame_depth_bytes
    cached_rgb_bytes = min(48, max(1, sampled_frames)) * (per_frame_rgb_bytes + per_frame_depth_bytes)

    if appearance_mode == "uv":
        # tri_map (4B) + weight/accum buffers (8B + 24B + 12B) ~ 48 B per texel
        texture_mem_bytes = int((int(atlas_size) ** 2) * 48)
    elif appearance_mode == "vertex":
        texture_mem_bytes = cached_rgb_bytes
    else:
        texture_mem_bytes = 0

    hw = hardware_capabilities()
    if backend in ("metal", "auto") and hw.get("metal_available") and operation_mode != "texture_only":
        rec_mib = float(hw.get("recommended_max_working_set_mib") or 2048.0)
        frame_pool_cap_bytes = min(int(rec_mib * 0.55 * 1024 * 1024), max(8 * 1024 * 1024, sampled_frames * per_frame_depth_bytes))
        gpu_memory_bytes = per_tile_halo_voxels * 8 + frame_pool_cap_bytes
    else:
        gpu_memory_bytes = 0

    peak_working_bytes = max(tsdf_working_bytes + cached_depth_bytes, texture_mem_bytes + (cached_rgb_bytes if appearance_mode == "uv" else 0))
    # Empirical mesh + texture calibration: ~2% of active halo cells cross zero-surface (~150 KB–2 MB/active tile PLY/GLB).
    est_surface_voxels_per_tile = max(64, int((tile_cells ** 2) * 2.2))
    avg_tri_per_tile = est_surface_voxels_per_tile * 2
    per_tile_ply_bytes = max(4096, avg_tri_per_tile * 36) if operation_mode != "texture_only" else 0
    est_png_bytes = int((int(atlas_size) ** 2) * 0.65) if appearance_mode == "uv" else 0
    per_tile_glb_bytes = int(avg_tri_per_tile * 42) + est_png_bytes

    effective_tiles = max(1 if tile_count > 0 else 0, non_empty_tiles)
    expected_output_bytes = effective_tiles * (per_tile_ply_bytes + per_tile_glb_bytes)
    temp_disk_bytes = max(per_tile_ply_bytes * 2, int(expected_output_bytes * 0.35))

    cfg_limits = {
        "max_tiles": 2000,
        "max_working_memory_mib": max(1024.0, float(hw.get("ram_gib", 8.0)) * 1024.0 * 0.65),
        "max_gpu_memory_mib": float(hw.get("recommended_max_working_set_mib") or 4096.0) * 0.85,
        "max_temp_disk_mib": 16384.0,
        **(limits or {}),
    }

    peak_mib = peak_working_bytes / (1024.0 ** 2)
    gpu_mib = gpu_memory_bytes / (1024.0 ** 2)
    temp_mib = temp_disk_bytes / (1024.0 ** 2)
    tex_mib = texture_mem_bytes / (1024.0 ** 2)
    out_mib = expected_output_bytes / (1024.0 ** 2)

    warnings: list[str] = []
    if tile_count > int(cfg_limits["max_tiles"]):
        warnings.append(f"Tile count {tile_count} exceeds configured limit ({int(cfg_limits['max_tiles'])}).")
    if peak_mib > float(cfg_limits["max_working_memory_mib"]):
        warnings.append(
            f"Estimated peak working memory ({peak_mib:.1f} MiB) exceeds limit ({float(cfg_limits['max_working_memory_mib']):.0f} MiB)."
        )
    if gpu_mib > float(cfg_limits["max_gpu_memory_mib"]):
        warnings.append(
            f"Estimated GPU budget ({gpu_mib:.1f} MiB) approaches/exceeds Metal limit ({float(cfg_limits['max_gpu_memory_mib']):.0f} MiB)."
        )
    if temp_mib > float(cfg_limits["max_temp_disk_mib"]):
        warnings.append(
            f"Estimated temporary disk usage ({temp_mib:.1f} MiB) exceeds limit ({float(cfg_limits['max_temp_disk_mib']):.0f} MiB)."
        )
    if backend != "sparse" and per_tile_halo_voxels > 2_000_000 and float(hw.get("ram_gib", 8.0)) < 16.0:
        warnings.append("Dense tile size is large for <=16 GiB unified memory; consider Sparse TSDF or Preview/Standard profile.")

    return {
        "schema_version": 1,
        "backend": backend,
        "operation_mode": operation_mode,
        "voxel_m": float(voxel_m),
        "tile_cells": int(tile_cells),
        "halo_cells": int(halo_cells),
        "total_frames": frame_stats["total_frames"],
        "sampled_frames": sampled_frames,
        "estimated_voxels": total_lattice_voxels,
        "estimated_tiles": tile_count,
        "estimated_non_empty_tiles": non_empty_tiles,
        "peak_working_memory_bytes": int(peak_working_bytes),
        "peak_working_memory_mib": round(peak_mib, 2),
        "gpu_memory_bytes": int(gpu_memory_bytes),
        "gpu_memory_mib": round(gpu_mib, 2),
        "temp_disk_bytes": int(temp_disk_bytes),
        "temp_disk_mib": round(temp_mib, 2),
        "texture_memory_bytes": int(texture_mem_bytes),
        "texture_memory_mib": round(tex_mib, 2),
        "expected_output_bytes": int(expected_output_bytes),
        "expected_output_mib": round(out_mib, 2),
        "exceeds_limits": bool(warnings),
        "warnings": warnings,
        "limits": cfg_limits,
        "note": "Analytical calibration from capture bounds and buffer footprints; wall-clock durations are intentionally omitted.",
    }
