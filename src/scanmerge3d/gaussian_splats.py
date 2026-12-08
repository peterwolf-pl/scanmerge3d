"""Experimental metric-aligned Gaussian Splatting visualization module (Phase 11.2).

Strict separation rule:
- Experimental photorealistic visualization ONLY.
- Never substitutes for verified metric TSDF/Object Capture geometry or survey measurements.
- Stored completely separately under <workspace>/experimental_splats/<name>/.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
from uuid import uuid4

import cv2
import numpy as np

from .pointcloud import _raster, depth_points
from .refinement_gate import metric_pose
from .tiles import atomic_json, index_frames, sha


def build_experimental_splats(
    captures: list[Path],
    output_dir: Path,
    *,
    network: dict | None = None,
    frame_step: int = 2,
    max_gaussians: int = 120_000,
    min_confidence: int = 2,
) -> dict:
    """Generate metric-aligned 3D Gaussian primitives from calibrated LiDAR+RGB sessions locally."""
    cap_paths = [Path(p).resolve() for p in captures]
    if not cap_paths:
        raise ValueError("Provide at least one capture session for experimental Gaussian Splatting")
    out = Path(output_dir).resolve()
    if out.exists():
        raise ValueError("Use a new experimental splats output directory")

    if network is not None:
        for s, mat in network.get("T_reference_session", {}).items():
            metric_pose(mat)

    frames, _ = index_frames(cap_paths, network, max(1, int(frame_step)))
    if not frames:
        raise ValueError("No calibrated depth+RGB frames available for splat generation")

    per_frame_budget = max(128, max_gaussians // len(frames))
    xyz_chunks, rgb_chunks, scale_chunks = [], [], []
    pose_records = []

    for fi, (folder, meta, K, T, P, w, h, _) in enumerate(frames):
        d = _raster(folder, meta["depth"], "<f4", "depth.f32le")
        conf = _raster(folder, meta["confidence"], "u1", "confidence.u8")
        bgr = cv2.imread(str(folder / "rgb.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None or bgr.shape[:2] != (h, w):
            continue
        rgb = bgr[:, :, ::-1]
        pts, u_f, v_f = depth_points(
            d, conf, (h, w), K, T, stride=2, min_confidence=min_confidence,
        )
        if len(pts) == 0:
            continue

        # Subsample deterministically to per-frame spatial budget
        step = max(1, len(pts) // per_frame_budget)
        pts = pts[::step][:per_frame_budget]
        u = np.clip(np.rint(u_f[::step][:per_frame_budget]).astype(int), 0, w - 1)
        v_px = np.clip(np.rint(v_f[::step][:per_frame_budget]).astype(int), 0, h - 1)
        cols = rgb[v_px, u].astype(np.float32) / 255.0

        # Depth-proportional Gaussian footprint in metric log-scale space
        z_m = np.linalg.norm(pts - T[:3, 3][None, :], axis=1)
        fx = max(10.0, float(K[0, 0]))
        pixel_size_m = (z_m / fx) * float(max(w / max(1, d.shape[1]), 2.0))
        log_scales = np.log(np.clip(pixel_size_m, 0.003, 0.08)).astype(np.float32)
        scales = np.column_stack([log_scales, log_scales, log_scales * 1.15])

        xyz_chunks.append(pts.astype(np.float32))
        rgb_chunks.append(cols)
        scale_chunks.append(scales)
        pose_records.append({
            "frame": folder.name,
            "T_reference_camera": T.tolist(),
            "intrinsics": np.asarray(K, float).tolist(),
        })

    if not xyz_chunks:
        raise ValueError("Zero valid Gaussian primitives generated from frames")

    all_xyz = np.vstack(xyz_chunks)[:max_gaussians]
    all_rgb = np.vstack(rgb_chunks)[:max_gaussians]
    all_scales = np.vstack(scale_chunks)[:max_gaussians]
    n_pts = len(all_xyz)

    # Convert linear RGB [0, 1] -> 3DGS SH0 coefficients: (c - 0.5) / C0
    c0 = 0.28209479177387814
    f_dc = ((all_rgb - 0.5) / c0).astype("<f4")
    opacities = np.full(n_pts, 1.8, dtype="<f4")  # sigmoid(1.8) ~ 0.858
    rots = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4"), (n_pts, 1))

    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f".{out.name}-{uuid4().hex}"
    stage.mkdir()
    try:
        ply_path = stage / "splats.ply"
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n_pts}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
            "property float opacity\n"
            "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
            "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
            "end_header\n"
        ).encode("ascii")
        rec_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
            ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
        ])
        arr = np.empty(n_pts, dtype=rec_dtype)
        arr["x"], arr["y"], arr["z"] = all_xyz[:, 0], all_xyz[:, 1], all_xyz[:, 2]
        arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
        arr["opacity"] = opacities
        arr["scale_0"], arr["scale_1"], arr["scale_2"] = all_scales[:, 0], all_scales[:, 1], all_scales[:, 2]
        arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = rots[:, 0], rots[:, 1], rots[:, 2], rots[:, 3]
        with ply_path.open("wb") as fp:
            fp.write(header)
            fp.write(arr.tobytes())

        manifest = {
            "schema_version": 1,
            "mode": "experimental_photorealistic_visualization",
            "presentation_category": "photorealistic_visualization",
            "is_metric_ground_truth": False,
            "never_substitute_metric_geometry": True,
            "warning": "Experimental Gaussian Splatting visualization aligned to metric poses; NOT verified metric geometry.",
            "reference": network.get("reference") if network is not None else cap_paths[0].name,
            "gaussian_count": n_pts,
            "imported_camera_poses": len(pose_records),
            "camera_poses": pose_records,
            "splat_file": "splats.ply",
            "splat_sha256": sha(ply_path),
            "bounds_m": [all_xyz.min(axis=0).tolist(), all_xyz.max(axis=0).tolist()],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(stage / "splat-manifest.json", manifest)
        stage.rename(out)
    except BaseException:
        import shutil
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return manifest


def load_splat_preview_bytes(splat_dir: Path, limit: int = 80_000) -> bytes:
    """Return packed float32 XYZ + uint8 RGB (15-byte stride) sample of Gaussian centers for Studio WebGL2."""
    d = Path(splat_dir)
    ply = d / "splats.ply"
    with ply.open("rb") as fp:
        nv = 0
        for _ in range(32):
            line = fp.readline(256).decode("ascii", errors="replace").strip()
            if line.startswith("element vertex "):
                nv = int(line.split()[-1])
            if line == "end_header":
                break
        rec_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
            ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
        ])
        arr = np.fromfile(fp, dtype=rec_dtype, count=nv)
    step = max(1, len(arr) // max(1, limit))
    sub = arr[::step][:limit]
    c0 = 0.28209479177387814
    out_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    out = np.empty(len(sub), dtype=out_dtype)
    out["x"], out["y"], out["z"] = sub["x"], sub["y"], sub["z"]
    out["r"] = np.rint(np.clip(sub["f_dc_0"] * c0 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    out["g"] = np.rint(np.clip(sub["f_dc_1"] * c0 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    out["b"] = np.rint(np.clip(sub["f_dc_2"] * c0 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out.tobytes()
