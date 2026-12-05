"""Stream a native capture into a colored metric binary PLY.

This is unoptimized depth back-projection, not fusion or a watertight mesh.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import cv2
import numpy as np
from .calibration import (
    load_calibration,
    has_distortion,
    has_rgb_depth_offset,
    depth_intrinsics,
    undistort_image,
)
from .capture import projection
from .layout import FRAME, frame_directories

VERTEX = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])


def depth_points(depth, confidence, rgb_shape, K, T, stride=2, min_confidence=2,
                 min_depth=0.15, max_depth=5.0):
    """Return float64 ARKit points and corresponding RGB pixel coordinates."""
    depth, confidence = map(np.asarray, (depth, confidence))
    K, T = np.asarray(K, float), np.asarray(T, float)
    projection(K, T)
    if depth.ndim != 2 or confidence.shape != depth.shape:
        raise ValueError("Invalid raster shapes")
    if stride < 1 or min_confidence not in (0, 1, 2) or not 0 < min_depth < max_depth:
        raise ValueError("Invalid sampling configuration")
    h, w = depth.shape
    rh, rw = rgb_shape
    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[yy, xx]
    valid = np.isfinite(z) & (z >= min_depth) & (z <= max_depth) & (confidence[yy, xx] >= min_confidence) & (confidence[yy, xx] <= 2)
    x, y, z = xx[valid], yy[valid], z[valid].astype(float)
    # ARKit sceneDepth is aligned to the camera image. Rescale pixel centers.
    u = (x + .5) * rw / w - .5
    v = (y + .5) * rh / h - .5
    rays = np.linalg.solve(K, np.vstack((u, v, np.ones_like(u))))
    rays *= z / rays[2]
    local = rays.T * [1, -1, -1]  # OpenCV camera axes -> ARKit camera axes
    return local @ T[:3, :3].T + T[:3, 3], u, v


def backproject(depth, confidence, rgb, K, T, stride=2, min_confidence=2,
                min_depth=0.15, max_depth=5.0):
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Invalid raster shapes")
    rh, rw = rgb.shape[:2]
    world, u, v = depth_points(depth, confidence, (rh, rw), K, T, stride,
                               min_confidence, min_depth, max_depth)
    colors = rgb[np.clip(np.rint(v).astype(int), 0, rh-1),
                 np.clip(np.rint(u).astype(int), 0, rw-1)]
    vertices = np.empty(len(world), dtype=VERTEX)
    for i, key in enumerate(("x", "y", "z")):
        vertices[key] = world[:, i]
    for i, key in enumerate(("red", "green", "blue")):
        vertices[key] = colors[:, i]
    return vertices


def _raster(folder, descriptor, dtype, expected_name):
    if descriptor["file"] != expected_name:
        raise ValueError("Unexpected raster filename")
    w, h = int(descriptor["width"]), int(descriptor["height"])
    dt = np.dtype(dtype)
    if not 0 < w <= 8192 or not 0 < h <= 8192 or descriptor["bytes_per_pixel"] != dt.itemsize:
        raise ValueError("Invalid raster descriptor")
    path = folder / expected_name
    if path.stat().st_size != w*h*dt.itemsize:
        raise ValueError("Raster byte length mismatch")
    return np.fromfile(path, dtype=dt).reshape(h, w)


def export_capture(root, output, stride=2, min_confidence=2, alignment=None, submap_corrections=None):
    root, output = Path(root), Path(output)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported capture schema")
    A = np.eye(4) if alignment is None else np.asarray(alignment, float)
    projection(np.eye(3), A)
    cal = load_calibration(root)
    use_dist = has_distortion(cal)
    T_rd = np.asarray(cal["T_rgb_depth"], float) if has_rgb_depth_offset(cal) else np.eye(4)
    map_cache = {}
    count = 0
    used_frames = 0
    skipped = 0
    # Keep only one frame and one binary spool in memory/disk at a time.
    with tempfile.TemporaryFile(dir=output.parent) as spool:
        for folder in frame_directories(root, manifest):
            meta = json.loads((folder / "frame.json").read_text())
            if not meta.get("depth") or not meta.get("confidence"):
                skipped += 1
                continue
            depth = _raster(folder, meta["depth"], "<f4", "depth.f32le")
            confidence = _raster(folder, meta["confidence"], "u1", "confidence.u8")
            bgr = cv2.imread(str(folder / "rgb.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if bgr is None or bgr.shape[:2] != (meta["rgb_height"], meta["rgb_width"]):
                raise ValueError(f"Image/calibration mismatch in {folder.name}")
            if use_dist:
                dist = cal["distortion"]
                bgr = undistort_image(bgr, meta["intrinsics"], dist, map_cache, cv2.INTER_LINEAR)
                Kd = depth_intrinsics(meta["intrinsics"], (meta["rgb_width"], meta["rgb_height"]), (depth.shape[1], depth.shape[0]))
                depth = undistort_image(depth, Kd, dist, map_cache, cv2.INTER_NEAREST)
                confidence = undistort_image(confidence, Kd, dist, map_cache, cv2.INTER_NEAREST)
            seg = folder.parent.name if manifest.get("schema_version") == 2 else ""
            M_sm = np.eye(4)
            if submap_corrections:
                f_idx = int(meta["index"]) if "index" in meta else int(FRAME.fullmatch(folder.name)[1])
                for e in submap_corrections:
                    if (not e.get("segment") or e["segment"] == seg) and int(e["index_lo"]) <= f_idx <= int(e["index_hi"]):
                        M_sm = np.asarray(e["M"], float)
                        break
            T_cam = M_sm @ (A @ np.asarray(meta["T_arkit_camera"], float)) @ T_rd
            vertices = backproject(depth, confidence, bgr[:,:,::-1], meta["intrinsics"],
                                   T_cam,
                                   stride, min_confidence)
            spool.write(vertices.tobytes())
            count += len(vertices)
            used_frames += 1
        if not count:
            raise ValueError("No valid depth points; RGB-only sessions require photogrammetry")
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            "comment ScanMerge3D unoptimized metric depth points\n"
            f"element vertex {count}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        ).encode("ascii")
        spool.seek(0)
        with output.open("xb") as f:
            try:
                f.write(header)
                shutil.copyfileobj(spool, f)
            except BaseException:
                f.close()
                output.unlink(missing_ok=True)
                raise
    return {"vertices": count, "used_frames": used_frames, "skipped_no_depth_or_confidence": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--min-confidence", type=int, choices=[0,1,2], default=2)
    parser.add_argument("--alignment", type=Path, help="Optional align output mapping this source to target")
    args = parser.parse_args()
    alignment = None if args.alignment is None else json.loads(args.alignment.read_text())["T_target_source"]
    print(json.dumps(export_capture(args.capture, args.output, args.stride, args.min_confidence, alignment)))


if __name__ == "__main__":
    main()
