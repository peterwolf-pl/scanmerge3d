"""Read native feasibility captures and reconstruct AprilTag corners on Mac.

No sensor data is fabricated; this is calibrated multi-view triangulation
using the unoptimized ARKit camera poses, not global bundle adjustment.
"""
from itertools import combinations
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .calibration import load_calibration, has_distortion, undistort_pixels
from .layout import frame_directories
from .marker_quality import score_marker
from .markers import dictionary
from .registration import rigid_fit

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


def _dlt(observations):
    A = []
    for P, (x, y), _ in observations:
        for row in (x * P[2] - P[0], y * P[2] - P[1]):
            norm = np.linalg.norm(row)
            if norm > 0:
                A.append(row / norm)
    if len(A) < 4:
        return None
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    h = vt[-1]
    if abs(h[3]) < 1e-10:
        return None
    return h[:3] / h[3]


def _reprojection_errors(point, observations):
    errors = np.empty(len(observations), dtype=float)
    hom = np.r_[point, 1.0]
    for i, (P, xy, _) in enumerate(observations):
        q = P @ hom
        if q[2] <= 0 or not np.isfinite(q).all():
            errors[i] = np.inf
        else:
            errors[i] = float(np.linalg.norm(q[:2] / q[2] - xy))
    return errors


def _refine_point(point0, observations):
    def residuals(p):
        hom = np.r_[p, 1.0]
        out = np.empty(2 * len(observations), dtype=float)
        for i, (P, xy, _) in enumerate(observations):
            q = P @ hom
            if abs(q[2]) < 1e-12:
                out[2*i:2*i+2] = 1e6
            else:
                out[2*i:2*i+2] = q[:2] / q[2] - xy
        return out
    return least_squares(residuals, point0, method="lm", max_nfev=30).x


def _check_geometry(point, inliers, max_error_px, min_baseline_m):
    if len(inliers) < 3:
        raise ValueError("Need at least three views")
    centers = np.array([c for _, _, c in inliers])
    if np.max(np.linalg.norm(centers[:, None] - centers[None, :], axis=2)) < min_baseline_m:
        raise ValueError("Insufficient camera baseline")
    errors = _reprojection_errors(point, inliers)
    if not np.all(np.isfinite(errors)):
        raise ValueError("Point behind camera")
    if float(np.max(errors)) > max_error_px:
        raise ValueError("Excessive reprojection error")
    rays = point - centers
    norms = np.linalg.norm(rays, axis=1)
    if np.any(norms < 1e-9):
        raise ValueError("Degenerate ray geometry")
    rays /= norms[:, None]
    parallax = np.degrees(np.arccos(np.clip(np.min(rays @ rays.T), -1, 1)))
    if parallax < 2:
        raise ValueError("Insufficient angular parallax")
    return float(np.max(errors))


def _baseline_pairs(centers, min_baseline_m, max_pairs=256):
    pairs = [(i, j) for i, j in combinations(range(len(centers)), 2)
             if np.linalg.norm(centers[i] - centers[j]) >= min_baseline_m]
    if len(pairs) > max_pairs:
        idx = np.linspace(0, len(pairs) - 1, max_pairs, dtype=int)
        pairs = [pairs[k] for k in idx]
    return pairs


def triangulate(observations, max_error_px=3.0, min_baseline_m=0.08):
    """Each observation is (3x4 projection, pixel xy, camera center xyz).

    Uses pair-seeded consensus to reject isolated motion/VIO outliers while
    strictly requiring >=3 consistent views, baseline, positive depth, and parallax.
    """
    if len(observations) < 3:
        raise ValueError("Need at least three views")
    centers = np.array([c for _, _, c in observations])
    if np.max(np.linalg.norm(centers[:, None] - centers[None, :], axis=2)) < min_baseline_m:
        raise ValueError("Insufficient camera baseline")
    if len(observations) == 3:
        pt = _dlt(observations)
        if pt is None:
            raise ValueError("Point at infinity")
        pt = _refine_point(pt, observations)
        return pt, _check_geometry(pt, observations, max_error_px, min_baseline_m)
    pairs = _baseline_pairs(centers, min_baseline_m)
    best_mask, best_score = None, None
    for i, j in pairs:
        pt = _dlt([observations[i], observations[j]])
        if pt is None:
            continue
        errors = _reprojection_errors(pt, observations)
        mask = errors <= max_error_px
        score = (int(mask.sum()), -float(np.sum(np.minimum(errors, max_error_px) ** 2)))
        if best_score is None or score > best_score:
            best_score, best_mask = score, mask
    if best_mask is None or int(best_mask.sum()) < 3:
        raise ValueError("Excessive reprojection error")
    inliers = [observations[k] for k in np.flatnonzero(best_mask)]
    for _ in range(5):
        pt = _dlt(inliers)
        if pt is None:
            raise ValueError("Point at infinity")
        pt = _refine_point(pt, inliers)
        errors = _reprojection_errors(pt, inliers)
        keep = errors <= max_error_px
        if int(keep.sum()) < 3:
            raise ValueError("Excessive reprojection error")
        if keep.all():
            break
        inliers = [inliers[k] for k in np.flatnonzero(keep)]
    max_err = _check_geometry(pt, inliers, max_error_px, min_baseline_m)
    return pt, max_err


def _triangulate_unconstrained(views, size_m, max_error_px, min_baseline_m):
    centers = np.array([c for _, _, c in views])
    if len(views) < 3 or np.max(np.linalg.norm(centers[:, None] - centers[None, :], axis=2)) < min_baseline_m:
        raise ValueError("Insufficient camera baseline")
    if len(views) == 3:
        inliers = views
    else:
        pairs = _baseline_pairs(centers, min_baseline_m)
        best_mask, best_score = None, None
        for i, j in pairs:
            pts = [_dlt([(views[i][0], views[i][1][k], views[i][2]),
                         (views[j][0], views[j][1][k], views[j][2])]) for k in range(4)]
            if any(p is None for p in pts):
                continue
            pts_arr = np.array(pts)
            pair_edges = np.linalg.norm(pts_arr - np.roll(pts_arr, 1, axis=0), axis=1)
            size_ok = int(np.max(np.abs(pair_edges - size_m)) <= max(0.01, size_m * 0.20))
            corner_errs = np.stack([
                _reprojection_errors(pts[k], [(P, xy[k], c) for P, xy, c in views])
                for k in range(4)
            ])
            worst_per_view = np.max(corner_errs, axis=0)
            mask = worst_per_view <= max_error_px
            score = (size_ok, int(mask.sum()), -float(np.sum(np.minimum(worst_per_view, max_error_px) ** 2)))
            if best_score is None or score > best_score:
                best_score, best_mask = score, mask
        if best_mask is None or int(best_mask.sum()) < 3:
            raise ValueError("Excessive reprojection error")
        inliers = [views[k] for k in np.flatnonzero(best_mask)]
    for _ in range(5):
        corners, corner_errs = [], []
        for k in range(4):
            obs_k = [(P, xy[k], c) for P, xy, c in inliers]
            pt = _dlt(obs_k)
            if pt is None:
                raise ValueError("Point at infinity")
            pt = _refine_point(pt, obs_k)
            corners.append(pt)
            corner_errs.append(_reprojection_errors(pt, obs_k))
        if len(views) == 3:
            break
        keep = np.max(np.stack(corner_errs), axis=0) <= max_error_px
        if int(keep.sum()) < 3:
            raise ValueError("Excessive reprojection error")
        if keep.all():
            break
        inliers = [inliers[k] for k in np.flatnonzero(keep)]
    errors = [_check_geometry(corners[k], [(P, xy[k], c) for P, xy, c in inliers],
                              max_error_px, min_baseline_m) for k in range(4)]
    corners = np.array(corners)
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    if np.max(np.abs(edges - size_m)) > max(0.005, size_m * 0.10):
        raise ValueError("Measured marker size inconsistent with reconstruction")
    # Validate diagonal lengths as well, reject sheared or folded squares.
    diagonals = np.linalg.norm(corners[:2] - corners[2:], axis=1)
    if np.max(np.abs(diagonals - size_m * np.sqrt(2))) > max(0.007, size_m * 0.14):
        raise ValueError("Invalid marker diagonal")
    return corners, inliers, max(errors), edges


def _fit_metric_square(views, size_m, max_error_px, min_baseline_m, intrinsics_poses=None):
    """Fit a rigid 6-DoF square of known edge length size_m when unconstrained DLT amplifies depth noise."""
    h = 0.5 * size_m
    sq = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)
    seeds = []
    if intrinsics_poses is not None:
        for (_, pts, _), (K, T_ac) in zip(views, intrinsics_poses):
            ok, rvec, tvec = cv2.solvePnP(sq, pts.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                T_cv = np.eye(4, dtype=np.float64)
                T_cv[:3, :3], _ = cv2.Rodrigues(rvec)
                T_cv[:3, 3] = tvec.ravel()
                seeds.append(T_ac @ ARKIT_FROM_CV @ T_cv)
    centers = np.array([c for _, _, c in views])
    for i, j in _baseline_pairs(centers, min_baseline_m, max_pairs=48):
        pts = [_dlt([(views[i][0], views[i][1][k], views[i][2]),
                     (views[j][0], views[j][1][k], views[j][2])]) for k in range(4)]
        if any(p is None for p in pts):
            continue
        try:
            seeds.append(rigid_fit(sq, np.array(pts, dtype=np.float64)))
        except ValueError:
            continue
    best = None
    for T0 in seeds:
        c0 = (sq @ T0[:3, :3].T) + T0[:3, 3]
        errs = np.stack([_reprojection_errors(c0[k], [(P, xy[k], c) for P, xy, c in views]) for k in range(4)])
        worst = np.max(errs, axis=0)
        mask = worst <= max_error_px
        sc = (int(mask.sum()), -float(np.sum(np.minimum(worst, max_error_px) ** 2)))
        if best is None or sc > best[0]:
            best = (sc, mask, T0)
    if best is None or best[0][0] < 3:
        raise ValueError("Excessive reprojection error")
    inliers = [views[k] for k in np.flatnonzero(best[1])]
    T_cur = best[2]
    for _ in range(4):
        x0 = np.r_[Rotation.from_matrix(T_cur[:3, :3]).as_rotvec(), T_cur[:3, 3]]
        def _res(x):
            R = Rotation.from_rotvec(x[:3]).as_matrix()
            c3 = (sq @ R.T) + x[3:]
            out = []
            for P, xy, _ in inliers:
                q = c3 @ P[:, :3].T + P[:, 3]
                z = np.where(q[:, 2] > 0.05, q[:, 2], 0.05)
                out.append((q[:, :2] / z[:, None] - xy).ravel())
            return np.concatenate(out)
        opt = least_squares(_res, x0, method="lm", max_nfev=40)
        T_cur = np.eye(4, dtype=np.float64)
        T_cur[:3, :3] = Rotation.from_rotvec(opt.x[:3]).as_matrix()
        T_cur[:3, 3] = opt.x[3:]
        c3 = (sq @ T_cur[:3, :3].T) + T_cur[:3, 3]
        errs = np.stack([_reprojection_errors(c3[k], [(P, xy[k], c) for P, xy, c in inliers]) for k in range(4)])
        keep = np.max(errs, axis=0) <= max_error_px
        if int(keep.sum()) < 3:
            raise ValueError("Excessive reprojection error")
        if keep.all():
            break
        inliers = [inliers[k] for k in np.flatnonzero(keep)]
    c3 = (sq @ T_cur[:3, :3].T) + T_cur[:3, 3]
    errors = [_check_geometry(c3[k], [(P, xy[k], c) for P, xy, c in inliers],
                              max_error_px, min_baseline_m) for k in range(4)]
    edges = np.linalg.norm(c3 - np.roll(c3, 1, axis=0), axis=1)
    return c3, inliers, max(errors), edges


def estimate_tag(views, size_m, max_views=60, max_error_px=3.0, min_baseline_m=0.08, *, intrinsics_poses=None):
    if not np.isfinite(size_m) or size_m <= 0:
        raise ValueError("Invalid measured tag size")
    total_views = len(views)
    if total_views < 3:
        raise ValueError("Need at least three views")
    # Cap quadratic baseline checks and retain samples across the trajectory.
    if total_views > max_views:
        sel = np.linspace(0, total_views - 1, max_views, dtype=int)
        views = [views[i] for i in sel]
        if intrinsics_poses is not None:
            intrinsics_poses = [intrinsics_poses[i] for i in sel]
    centers = np.array([c for _, _, c in views])
    if np.max(np.linalg.norm(centers[:, None] - centers[None, :], axis=2)) < min_baseline_m:
        raise ValueError("Insufficient camera baseline")
    try:
        corners, inliers, max_err, edges = _triangulate_unconstrained(views, size_m, max_error_px, min_baseline_m)
    except ValueError as exc:
        if str(exc) not in (
            "Measured marker size inconsistent with reconstruction",
            "Invalid marker diagonal",
            "Excessive reprojection error",
        ):
            raise
        try:
            corners, inliers, max_err, edges = _fit_metric_square(
                views, size_m, max_error_px, min_baseline_m, intrinsics_poses=intrinsics_poses
            )
        except ValueError:
            raise exc
    return corners.tolist(), {"views": len(inliers), "total_views": total_views,
                               "max_reprojection_px": max_err,
                               "edge_lengths_m": edges.tolist()}


def extract(root, registry):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported capture schema")
    if registry.get("family") != "tag36h11":
        raise ValueError("Expected tag36h11 registry")
    sizes = {}
    checkpoints = set()
    for entry in registry["markers"]:
        tag = int(entry["tag_id"])
        if tag in sizes or not 0 <= tag < 587:
            raise ValueError("Duplicate or invalid registry ID")
        # No nominal-size substitution: operator must measure printed labels.
        sizes[tag] = entry.get("measured_size_m")
        if entry.get("is_checkpoint"):
            checkpoints.add(tag)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    detector = cv2.aruco.ArucoDetector(dictionary(), params)
    cal = load_calibration(root)
    use_dist = has_distortion(cal)
    observations = {}
    intrinsics_poses = {}
    native_telemetry = {}
    focal_samples = []
    max_rgb_width = 0
    rejected_frames = []
    frame_count = 0
    previous_timestamp = -float("inf")
    for folder in frame_directories(root, manifest):
        try:
            meta = json.loads((folder / "frame.json").read_text())
            timestamp = float(meta["timestamp_s"])
            if not np.isfinite(timestamp) or timestamp <= previous_timestamp:
                raise ValueError("Non-monotonic timestamp")
            K = np.asarray(meta["intrinsics"], float)
            T_ac = np.asarray(meta["T_arkit_camera"], float)
            P = projection(K, T_ac)
            center = T_ac[:3, 3]
            max_rgb_width = max(max_rgb_width, int(meta["rgb_width"]))
            focal_samples.append(float(0.5 * (K[0, 0] + K[1, 1])))
            tags_path = folder / "apriltags.json"
            frame_native = {}
            if tags_path.is_file() and not tags_path.is_symlink():
                native_dets = json.loads(tags_path.read_text()).get("detections", [])
                for d in native_dets:
                    tid = int(d["id"])
                    frame_native[tid] = d
                if not any(tag in sizes for tag in frame_native):
                    previous_timestamp = timestamp
                    frame_count += 1
                    continue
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
                    pts = xy.reshape(4, 2)
                    if use_dist:
                        pts = undistort_pixels(pts, meta["intrinsics"], cal["distortion"])
                    observations.setdefault(tag, []).append((P, pts, center))
                    intrinsics_poses.setdefault(tag, []).append((K, T_ac))
                    if tag in frame_native:
                        nd = frame_native[tag]
                        if nd.get("decision_margin") is not None:
                            native_telemetry.setdefault(tag, {"margins": [], "hammings": []})["margins"].append(float(nd["decision_margin"]))
                        if nd.get("hamming") is not None:
                            native_telemetry.setdefault(tag, {"margins": [], "hammings": []})["hammings"].append(int(nd["hamming"]))
        except (ValueError, KeyError, OSError, TypeError, cv2.error, np.linalg.LinAlgError) as exc:
            rejected_frames.append({"frame": folder.name, "reason": str(exc)})
    focal_px = float(np.median(focal_samples)) if focal_samples else None
    eff_max_error_px = 4.5 if max_rgb_width >= 1280 else 3.0
    result = {"units": "m", "family": "tag36h11", "session_id": manifest["session_id"],
              "corners": {}, "checkpoint_corners": {}, "quality": {}, "marker_reports": {},
              "rejected_tags": {}, "rejected_frames": rejected_frames,
              "processed_frames": frame_count, "capture_state": manifest.get("state")}
    for tag, views in observations.items():
        tel = native_telemetry.get(tag, {})
        is_cp = tag in checkpoints
        try:
            if sizes[tag] is None:
                raise ValueError("Printed marker size not measured")
            corners, quality = estimate_tag(
                views,
                float(sizes[tag]),
                max_error_px=eff_max_error_px,
                intrinsics_poses=intrinsics_poses.get(tag),
            )
            if is_cp:
                result["checkpoint_corners"][str(tag)] = corners
            else:
                result["corners"][str(tag)] = corners
            result["quality"][str(tag)] = quality
            result["marker_reports"][str(tag)] = score_marker(
                tag, views,
                size_m=float(sizes[tag]),
                corners_3d=corners,
                reprojection_error_px=quality.get("max_reprojection_px"),
                decision_margins=tel.get("margins") or None,
                hammings=tel.get("hammings") or None,
                focal_px=focal_px,
                is_checkpoint=is_cp,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            result["rejected_tags"][str(tag)] = str(exc)
            result["marker_reports"][str(tag)] = score_marker(
                tag, views,
                size_m=float(sizes[tag]) if sizes[tag] is not None else None,
                decision_margins=tel.get("margins") or None,
                hammings=tel.get("hammings") or None,
                focal_px=focal_px,
                rejection_reason=str(exc),
                is_checkpoint=is_cp,
            )
    for tag, size in sizes.items():
        if str(tag) not in result["marker_reports"]:
            result["marker_reports"][str(tag)] = score_marker(
                tag, [],
                size_m=float(size) if size is not None else None,
                is_checkpoint=(tag in checkpoints),
            )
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
