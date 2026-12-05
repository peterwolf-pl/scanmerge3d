"""Read native feasibility captures and reconstruct AprilTag corners on Mac.

No sensor data is fabricated; this is calibrated multi-view triangulation
using the unoptimized ARKit camera poses, not global bundle adjustment.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .markers import dictionary
from .layout import frame_directories

ARKIT_FROM_CV = np.diag([1., -1., -1., 1.])


def projection(K, T_arkit_camera):
    K, T = np.asarray(K, float), np.asarray(T_arkit_camera, float)
    if K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(T).all():
        raise ValueError("Invalid camera calibration")
    R = T[:3, :3]
    if (not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(R), 1, atol=1e-3)
            or min(K[0, 0], K[1, 1]) <= 0):
        raise ValueError("Invalid rigid pose or focal length")
    return K @ (ARKIT_FROM_CV @ np.linalg.inv(T))[:3]


def triangulate(observations, max_error_px=3.0, min_baseline_m=0.08):
    """Each observation is (3x4 projection, pixel xy, camera center xyz).

    Require positive depth, spatial baseline and bounded reprojection error.
    Strict rejection rather than optimistic recovery from bad observations.
    """
    if len(observations) < 3:
        raise ValueError("Need at least three views")
    centers = np.array([c for _, _, c in observations])
    if np.max(np.linalg.norm(centers[:, None] - centers[None, :], axis=2)) < min_baseline_m:
        raise ValueError("Insufficient camera baseline")
    A = []
    for P, (x, y), _ in observations:
        for row in (x * P[2] - P[0], y * P[2] - P[1]):
            A.append(row / np.linalg.norm(row))
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    h = vt[-1]
    if abs(h[3]) < 1e-10:
        raise ValueError("Point at infinity")
    point = h[:3] / h[3]
    errors = []
    for P, xy, _ in observations:
        q = P @ np.r_[point, 1.]
        if q[2] <= 0:
            raise ValueError("Point behind camera")
        errors.append(float(np.linalg.norm(q[:2] / q[2] - xy)))
    if max(errors) > max_error_px:
        raise ValueError("Excessive reprojection error")
    rays = point - centers
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    parallax = np.degrees(np.arccos(np.clip(np.min(rays @ rays.T), -1, 1)))
    if parallax < 2:
        raise ValueError("Insufficient angular parallax")
    return point, max(errors)


def estimate_tag(views, size_m, max_views=60):
    if not np.isfinite(size_m) or size_m <= 0:
        raise ValueError("Invalid measured tag size")
    # Cap quadratic baseline checks and retain samples across the trajectory.
    if len(views) > max_views:
        views = [views[i] for i in np.linspace(0, len(views)-1, max_views, dtype=int)]
    corners, errors = [], []
    for i in range(4):
        p, e = triangulate([(P, xy[i], center) for P, xy, center in views])
        corners.append(p)
        errors.append(e)
    corners = np.array(corners)
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    if np.max(np.abs(edges - size_m)) > max(0.005, size_m * 0.10):
        raise ValueError("Measured marker size inconsistent with reconstruction")
    # Validate diagonal lengths as well, reject sheared or folded squares.
    diagonals = np.linalg.norm(corners[:2] - corners[2:], axis=1)
    if np.max(np.abs(diagonals - size_m * np.sqrt(2))) > max(0.007, size_m * 0.14):
        raise ValueError("Invalid marker diagonal")
    return corners.tolist(), {"views": len(views), "max_reprojection_px": max(errors),
                               "edge_lengths_m": edges.tolist()}


def extract(root, registry):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported capture schema")
    if registry.get("family") != "tag36h11":
        raise ValueError("Expected tag36h11 registry")
    sizes = {}
    for entry in registry["markers"]:
        tag = int(entry["tag_id"])
        if tag in sizes or not 0 <= tag < 587:
            raise ValueError("Duplicate or invalid registry ID")
        # No nominal-size substitution: operator must measure printed labels.
        sizes[tag] = entry.get("measured_size_m")
    detector = cv2.aruco.ArucoDetector(dictionary())
    observations = {}
    rejected_frames = []
    frame_count = 0
    previous_timestamp = -float("inf")
    for folder in frame_directories(root, manifest):
        try:
            meta = json.loads((folder / "frame.json").read_text())
            timestamp = float(meta["timestamp_s"])
            if not np.isfinite(timestamp) or timestamp <= previous_timestamp:
                raise ValueError("Non-monotonic timestamp")
            P = projection(meta["intrinsics"], meta["T_arkit_camera"])
            center = np.asarray(meta["T_arkit_camera"], float)[:3, 3]
            image = cv2.imread(str(folder / "rgb.jpg"), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None or image.shape != (meta["rgb_height"], meta["rgb_width"]):
                raise ValueError("Image/calibration dimension mismatch")
            previous_timestamp = timestamp
            corners, ids, _ = detector.detectMarkers(image)
            frame_count += 1
            if ids is None:
                continue
            ids = ids.ravel().tolist()
            for xy, tag in zip(corners, ids):
                if tag in sizes and ids.count(tag) == 1:
                    observations.setdefault(tag, []).append((P, xy.reshape(4, 2), center))
        except (ValueError, KeyError, OSError, TypeError, cv2.error, np.linalg.LinAlgError) as exc:
            rejected_frames.append({"frame": folder.name, "reason": str(exc)})
    result = {"units": "m", "family": "tag36h11", "session_id": manifest["session_id"],
              "corners": {}, "quality": {}, "rejected_tags": {}, "rejected_frames": rejected_frames,
              "processed_frames": frame_count, "capture_state": manifest.get("state")}
    for tag, views in observations.items():
        try:
            if sizes[tag] is None:
                raise ValueError("Printed marker size not measured")
            corners, quality = estimate_tag(views, float(sizes[tag]))
            result["corners"][str(tag)] = corners
            result["quality"][str(tag)] = quality
        except (ValueError, np.linalg.LinAlgError) as exc:
            result["rejected_tags"][str(tag)] = str(exc)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("registry", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    result = extract(args.capture, registry)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Accepted {len(result['corners'])} tags; rejected {len(result['rejected_tags'])} tags; "
          f"processed {result['processed_frames']} frames.")
    return 0 if len(result["corners"]) >= 3 else 2


if __name__ == "__main__":
    raise SystemExit(main())
