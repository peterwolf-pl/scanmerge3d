"""Bounded marker-free registration of two metric LiDAR tracking sessions.

Column-vector convention: T_target_source maps moving ARKit coordinates into
reference ARKit coordinates. All registration math is float64 and rigid.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .calibration import depth_intrinsics, has_distortion, load_calibration, undistort_image
from .layout import frame_directories
from .pointcloud import _raster, depth_points
from .registration import rigid_fit, transform_points

MAX_FRAMES = 48
MAX_SAMPLES = 120_000
VOXEL = .032
FIT_LIMIT = 4_800
CHECK_LIMIT = 1_800
MIN_CHECK = 120
COARSE_GATE = .105
CHECK_GATE = .060
MIN_OVERLAP = .55
MAX_INLIER_RMSE = .037
HYPOTHESES_PER_DIRECTION = 180_000
MAX_SCORED_PER_DIRECTION = 8_000
MAX_BASINS = 24
NORMAL_NEIGHBOR_COUNTS = (18, 12, 8)
NORMAL_MAX_RADIUS = .14
NORMAL_MAX_SPREAD = .08
MIN_MANUAL_PAIRS, MAX_MANUAL_PAIRS = 3, 12
MANUAL_MIN_SEPARATION = .15
MANUAL_MAX_EDGE_ERROR = .10
MANUAL_MAX_RMSE = .05
MANUAL_MAX_POINT_ERROR = .085
MANUAL_HOLDOUT_RADIUS = .075


class GeometryRejected(ValueError):
    def __init__(self, reason, report):
        super().__init__(reason)
        self.report = {**report, "accepted": False, "reason": reason}


def sample_session(capture, *, stats=None):
    """Use depth, confidence, calibrated intrinsics and poses, not RGB/tags."""
    capture = Path(capture)
    manifest = json.loads((capture / "manifest.json").read_text())
    if manifest.get("state") != "complete":
        raise ValueError("Geometry-only mode requires complete LiDAR captures")
    frames = frame_directories(capture, manifest)
    indices = np.linspace(0, len(frames) - 1, min(len(frames), MAX_FRAMES), dtype=int)
    if stats is None:
        stats = {}
    stats.update(frames=len(frames), sampled_frames=len(indices), sampled_depth_frames=0,
                 sampled_depth_confidence_frames=0, normal_depth_confidence_frames=0,
                 contributing_frames=0, usable_points=0)
    cal = load_calibration(capture) or {}
    extrinsic = np.asarray(cal.get("T_rgb_depth", np.eye(4)), dtype=float)
    chunks = []
    quota = MAX_SAMPLES // MAX_FRAMES
    for i in indices:
        folder = frames[i]
        meta = json.loads((folder / "frame.json").read_text())
        if not meta.get("depth"):
            continue
        stats["sampled_depth_frames"] += 1
        if not meta.get("confidence"):
            continue
        stats["sampled_depth_confidence_frames"] += 1
        if meta.get("tracking", "normal") != "normal":
            continue
        stats["normal_depth_confidence_frames"] += 1
        for key in ("depth", "confidence"):
            if not all(0 < int(meta[key][axis]) <= 1024 for axis in ("width", "height")):
                raise ValueError("Geometry-only depth sampling supports rasters up to 1024 × 1024")
        depth = _raster(folder, meta["depth"], "<f4", "depth.f32le")
        confidence = _raster(folder, meta["confidence"], "u1", "confidence.u8")
        K = meta["intrinsics"]
        h, w = int(meta["rgb_height"]), int(meta["rgb_width"])
        if has_distortion(cal):
            Kd = depth_intrinsics(K, (w, h), depth.shape[::-1])
            depth = undistort_image(depth, Kd, cal["distortion"], interpolation=cv2.INTER_NEAREST)
            confidence = undistort_image(confidence, Kd, cal["distortion"], interpolation=cv2.INTER_NEAREST)
        stride = max(1, int(np.ceil(np.sqrt(depth.size / quota))))
        points, _, _ = depth_points(depth, confidence, (h, w), K,
                                    np.asarray(meta["T_arkit_camera"], dtype=float) @ extrinsic, stride)
        if len(points) > quota:
            points = points[np.linspace(0, len(points) - 1, quota, dtype=int)]
        if len(points):
            chunks.append(points)
            stats["contributing_frames"] += 1
            stats["usable_points"] += len(points)
    if not chunks:
        if not stats["sampled_depth_frames"]:
            raise ValueError("No depth in sampled frames; select a room LiDAR capture. Object photos are a separate photogrammetry input")
        if not stats["sampled_depth_confidence_frames"]:
            raise ValueError("Sampled depth frames lack confidence rasters; use a capture with LiDAR confidence data")
        if not stats["normal_depth_confidence_frames"]:
            raise ValueError("No sampled depth/confidence pair with normal tracking; recapture with stable tracking")
        raise ValueError("No high-confidence LiDAR points in the sampled 0.15–5 m range; recapture reliable shared surfaces")
    return np.concatenate(chunks)


def _spatial_points(points, voxel):
    # One representative per occupied cell, independent of frame dwell time.
    _, ids, counts = np.unique(np.floor(points / voxel).astype(np.int64), axis=0,
                               return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(ids, weights=axis) for axis in points.T]) / counts[:, None]


def fit_manual_seed(source_marks, target_marks):
    """Proper metric SE(3), with no rescaling, reflection or discarded clicks."""
    a, b = (np.asarray(marks, dtype=np.float64) for marks in (source_marks, target_marks))
    if (a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3
            or not MIN_MANUAL_PAIRS <= len(a) <= MAX_MANUAL_PAIRS
            or any(not np.isfinite(p).all() or np.max(np.abs(p)) > 1e4 for p in (a, b))):
        raise ValueError("Manual start requires 3–12 finite paired preview points")
    lengths = []
    i, j = np.triu_indices(len(a), 1)
    for points in (a, b):
        lengths.append(np.linalg.norm(points[i] - points[j], axis=1))
        if lengths[-1].min() < MANUAL_MIN_SEPARATION:
            raise ValueError("Manual points must be at least 15 cm apart in each preview")
        spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False) / np.sqrt(len(points))
        if spread[1] < max(.055, .12 * spread[0]):
            raise ValueError("Manual points are nearly collinear; choose a wide triangle or more spread-out points")
    if np.max(np.abs(lengths[0] - lengths[1])) > MANUAL_MAX_EDGE_ERROR:
        raise ValueError("Manual pair distances disagree; check pair order and physical features")
    T = rigid_fit(a, b)
    residuals = np.linalg.norm(transform_points(T, a) - b, axis=1)
    rmse = float(np.sqrt(np.mean(residuals**2)))
    if rmse > MANUAL_MAX_RMSE or max(residuals) > MANUAL_MAX_POINT_ERROR:
        raise ValueError("Manual pairs do not agree under one rigid transform")
    return T, {"pair_residuals_m": residuals.tolist(), "pair_rmse_m": rmse}


def _split(raw, rng, manual_marks=None, *, stats=None):
    p = np.asarray(raw, dtype=float)
    if (p.ndim != 2 or p.shape[1] != 3 or not 1 <= len(p) <= MAX_SAMPLES
            or not np.isfinite(p).all() or np.max(np.abs(p)) > 1e4):
        raise ValueError("Invalid bounded LiDAR sample")
    if stats is None:
        stats = {}
    stats.update(usable_points=len(p), extent_xyz_m=np.ptp(p, axis=0).tolist())
    p = _spatial_points(p, VOXEL)
    order = rng.permutation(len(p))
    n = min(CHECK_LIMIT, len(p) // 3)
    stats.update(occupied_cells=len(p), voxel_m=VOXEL, holdout_quota=n, minimum_holdout=MIN_CHECK)
    if n < MIN_CHECK:
        raise ValueError(f"Insufficient spatial LiDAR samples: {stats['usable_points']} usable points occupy "
                         f"{len(p)} cells at {VOXEL:g} m ({n}/{MIN_CHECK} withheld); "
                         "capture broader overlapping, distinctive 3D surfaces with reliable depth")
    # Keep the non-withheld spatial cells as a denser normal-support cloud;
    # only the fit prefix contributes points to matching and pose fitting.
    if manual_marks is None:
        check, support = p[order[:n]], p[order[n:]]
    else:
        # Do not let clicked landmarks or their immediate neighbors validate
        # their own seed. Keep the normal withheld quota, or reject.
        eligible = cKDTree(manual_marks).query(p[order])[0] > MANUAL_HOLDOUT_RADIUS
        stats["holdout_eligible_outside_marks"] = int(np.count_nonzero(eligible))
        if stats["holdout_eligible_outside_marks"] < n:
            raise ValueError(f"Only {np.count_nonzero(eligible)}/{n} required withheld cells are outside "
                             "the manual landmark neighborhoods; capture broader shared surfaces")
        held = np.flatnonzero(eligible)[:n]
        keep = np.ones(len(order), dtype=bool)
        keep[held] = False
        check, support = p[order[held]], p[order[keep]]
    fit = support[:FIT_LIMIT]
    stats.update(withheld_samples=len(check), fitting_samples=len(fit))
    spread = np.linalg.svd(fit - fit.mean(axis=0), compute_uv=False) / np.sqrt(len(fit))
    stats["principal_rms_spread_m"] = spread.tolist()
    if spread[-1] < max(.035, .045 * spread[0]):
        raise ValueError("Degenerate LiDAR geometry: need nonplanar, spatially distributed surfaces")
    return fit, check, support


def _features(points, tree, rng):
    # Rotation-invariant local shape: bounded neighborhoods, multiscale
    # covariance spectra and centroid offsets. Do not assign
    # a unique match here; keep repeated features for competing hypotheses.
    keys = _spatial_points(points, .060)
    if len(keys) > 900:
        keys = keys[rng.choice(len(keys), 900, replace=False)]
    k_q = min(384, len(points))
    d, idx = tree.query(keys, k=k_q, distance_upper_bound=0.365)
    valid = np.isfinite(d)
    safe_idx = np.where(valid, idx, 0)
    offsets = points[safe_idx] - keys[:, None, :]
    features = []
    for r in (.105, .205, .365):
        w = np.where(valid, np.maximum(1 - (d / r) ** 2, 0) ** 2, 0.0)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        dp = offsets / r
        mean = np.einsum('nk,nki->ni', w, dp)
        cov = np.einsum('nk,nki,nkj->nij', w, dp, dp) - mean[:, :, None] * mean[:, None, :]
        features.extend((np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0)),
                         np.linalg.norm(mean, axis=1, keepdims=True)))
    # Exclude straight lines/isolated samples, which have unreliable descriptors.
    good = (d[:, min(7, k_q - 1)] < .14) & (features[0][:, 1] > .07)
    return keys[good], np.column_stack(features)[good]


def _hypotheses(a, af, b, bf, rng):
    if min(len(a), len(b)) < 30:
        return np.empty((0, 4, 4))
    _, matches = cKDTree(bf).query(af, k=8)
    # Test metric triangle consistency before the batched proper SVD fits.
    # Half the draws favor close descriptors; half keep all eight alternatives.
    ids = rng.integers(len(a), size=(HYPOTHESES_PER_DIRECTION, 3))
    rank = rng.integers(8, size=ids.shape)
    rank[:len(rank)//2] %= 3
    pa, pb = a[ids], b[matches[ids, rank]]
    edges_a = pa - pa[:, [1, 2, 0]]
    edges_b = pb - pb[:, [1, 2, 0]]
    da, db = (np.linalg.norm(edges, axis=2) for edges in (edges_a, edges_b))
    good = ((da.min(axis=1) > .16) & (db.min(axis=1) > .14)
            & (np.max(np.abs(da - db), axis=1) < .055)
            & (np.linalg.norm(np.cross(edges_a[:, 0], edges_a[:, 1]), axis=1) > .085 * da.max(axis=1))
            & (np.linalg.norm(np.cross(edges_b[:, 0], edges_b[:, 1]), axis=1) > .075 * db.max(axis=1)))
    pa, pb = pa[good], pb[good]
    if len(pa) > MAX_SCORED_PER_DIRECTION:
        # Do not silently drop hypotheses in a highly aliased search.
        raise ValueError("Geometry is too repetitive for the bounded pose search")
    am, bm = pa.mean(axis=1, keepdims=True), pb.mean(axis=1, keepdims=True)
    u, _, vt = np.linalg.svd((pa - am).transpose(0, 2, 1) @ (pb - bm))
    v = vt.transpose(0, 2, 1)
    v[:, :, -1] *= np.linalg.det(v @ u.transpose(0, 2, 1))[:, None]
    R = v @ u.transpose(0, 2, 1)
    T = np.repeat(np.eye(4)[None], len(R), axis=0)
    T[:, :3, :3] = R
    T[:, :3, 3] = (bm - am @ R.transpose(0, 2, 1))[:, 0]
    return T


def _separated(a, b, center, distance, degrees):
    cos_angle = ((a[:3, :3] * b[:3, :3]).sum() - 1) / 2
    displacement = (a[:3, :3] - b[:3, :3]) @ center + a[:3, 3] - b[:3, 3]
    return cos_angle < np.cos(np.deg2rad(degrees)) or np.linalg.norm(displacement) > distance


def _motion_score(d1, d2, gate):
    # Unmatched samples still cost the full gate in both directions.
    return float(np.sqrt((np.mean(np.minimum(d1, gate)**2) +
                          np.mean(np.minimum(d2, gate)**2)) * .5))


def _coarse(poses, source, target, center):
    p, at = source
    q, bt = target
    scores = []
    for start in range(0, len(poses), 64):
        T = poses[start:start + 64]
        R, t = T[:, :3, :3], T[:, None, :3, 3]
        d1, _ = bt.query(p[:192] @ R.transpose(0, 2, 1) + t, distance_upper_bound=COARSE_GATE)
        d2, _ = at.query((q[:192] - t) @ R, distance_upper_bound=COARSE_GATE)
        for i in np.flatnonzero(np.minimum(np.mean(np.isfinite(d1), axis=1),
                                           np.mean(np.isfinite(d2), axis=1)) >= .30):
            scores.append((_motion_score(d1[i], d2[i], COARSE_GATE), start + int(i)))
    chosen = []
    for score, idx in sorted(scores):
        pose = poses[idx]
        if chosen and score > chosen[0][0] + .019:
            break
        if all(_separated(pose, existing, center, .10, 7) for _, existing in chosen):
            chosen.append((score, pose))
            if len(chosen) > MAX_BASINS:
                raise ValueError("Too many competing coarse poses; recapture distinctive overlapping surfaces")
    return chosen


def _icp(initial, source, target, center):
    p, at = source
    q, bt = target
    T = initial

    def matches(M, gate):
        R, t = M[:3, :3], M[:3, 3]
        moved = p @ R.T + t
        d1, i = bt.query(moved, distance_upper_bound=gate)
        d2, j = at.query((q - t) @ R, distance_upper_bound=gate)
        return moved, d1, i, d2, j

    # Trim each direction separately so one densely captured side cannot
    # dominate. Reject updates that lose the fixed-population clipped score.
    for _ in range(20):
        moved, d1, i, d2, j = matches(T, COARSE_GATE)
        keep = []
        for d in (d1, d2):
            valid = np.flatnonzero(np.isfinite(d))
            keep.append(valid[np.argsort(d[valid], kind='stable')[:int(.8 * len(valid))]])
        a, b = keep
        if min(len(a), len(b)) < 40:
            break
        delta = rigid_fit(np.vstack((moved[a], moved[j[b]])), np.vstack((q[i[a]], q[b])))
        proposal = delta @ T
        if _separated(initial, proposal, center, .17, 15):
            break
        _, e1, _, e2, _ = matches(proposal, COARSE_GATE)
        improvement = _motion_score(d1, d2, COARSE_GATE) - _motion_score(e1, e2, COARSE_GATE)
        if improvement < 0:
            break
        T = proposal
        if improvement < .00005:
            break
    _, d1, _, d2, _ = matches(T, CHECK_GATE)
    return _motion_score(d1, d2, CHECK_GATE), T


def _normals(tree, points):
    # Use the largest locally supported neighborhood. In sparse areas a
    # fixed 18-point neighborhood can reach outside the local surface patch.
    # Shrink for spatial extent only, not to rescue a failed shape test.
    distances, idx = tree.query(points, k=NORMAL_NEIGHBOR_COUNTS[0],
                                distance_upper_bound=NORMAL_MAX_RADIUS)
    normal = np.zeros_like(points, dtype=float)
    surface = np.zeros(len(points), dtype=bool)
    pending = np.ones(len(points), dtype=bool)
    for k in NORMAL_NEIGHBOR_COUNTS:
        candidates = np.flatnonzero(pending & np.isfinite(distances[:, k - 1]))
        if not len(candidates):
            continue
        p = tree.data[idx[candidates, :k]]
        p -= p.mean(axis=1, keepdims=True)
        vals, vecs = np.linalg.eigh(p.transpose(0, 2, 1) @ p / k)
        local = vals[:, 2] < NORMAL_MAX_SPREAD**2
        usable = (local & (vals[:, 0] < .18 * vals[:, 1])
                  & (vals[:, 1] > .15 * vals[:, 2]) & (vals[:, 1] > 1e-6))
        normal[candidates[usable]] = vecs[usable, :, 0]
        surface[candidates[usable]] = True
        pending[candidates[local]] = False
    return normal, surface


def _normal_eligibility(source, target):
    info = {}
    for name, a, b in (("source_to_target", source, target), ("target_to_source", target, source)):
        eligible_check = int(np.count_nonzero(a[5]))
        eligible_destination_fit = int(np.count_nonzero(b[2]))
        # A fit point can serve multiple queries, so the destination fit
        # fraction does not bound overlap (except when that count is zero).
        info[name] = {"eligible_check_samples": eligible_check, "check_samples": len(a[5]),
                      "eligible_destination_fit_samples": eligible_destination_fit,
                      "destination_fit_samples": len(b[2]),
                      "overlap_ceiling": eligible_check / len(a[5]) if eligible_destination_fit else 0.}
    return info


def _validate(T, source, target):
    # Query withheld spatial cells against the opposite FIT cloud in each
    # direction; never optimize with these samples. Normals are unoriented.
    R, t = T[:3, :3], T[:3, 3]
    info = {}
    sites, normals, errors = [], [], []
    for name, a, b, inverse in (("source_to_target", source, target, False),
                                 ("target_to_source", target, source, True)):
        points, normal, surface = a[3:]
        query = (points - t) @ R if inverse else points @ R.T + t
        query_norm = normal @ (R if inverse else R.T)
        dist, ix = b[0].query(query, distance_upper_bound=CHECK_GATE)
        hit = np.flatnonzero(np.isfinite(dist) & surface)
        match = ix[hit]
        consistent = b[2][match] & (np.abs(np.einsum('ij,ij->i', query_norm[hit], b[1][match])) >= .78)
        hit = hit[consistent]
        overlap = len(hit) / len(points)
        dst_norm = b[1][ix[hit]]
        sites.append(points[hit] if inverse else query[hit])
        normals.append(dst_norm @ R.T if inverse else dst_norm)
        clipped = np.full(len(points), CHECK_GATE)
        clipped[hit] = dist[hit]
        errors.append(clipped)
        info[name] = {"overlap": overlap, "check_samples": len(points), "matched_surface_samples": len(hit),
                      "inlier_rmse_m": float(np.sqrt(np.mean(dist[hit]**2))) if len(hit) else None}
    p = np.concatenate(sites)
    n = np.concatenate(normals)
    eigen = np.zeros(6)
    radius = 0.
    if len(p) >= 60:
        p -= p.mean(0)
        radius = float(np.sqrt(np.mean(np.sum(p**2, axis=1))))
        # Radius-normalized point-to-plane information: detects directions
        # where surfaces can slide/spin without a meaningful residual change.
        J = np.column_stack((np.cross(p / max(radius, .001), n), n))
        eigen = np.linalg.eigvalsh(J.T @ J / len(p))
    info["symmetric_clipped_rmse_m"] = _motion_score(*errors, CHECK_GATE)
    info["normalized_information_eigenvalues"] = eigen.tolist()
    info["support_radius_m"] = radius
    info["observable"] = bool(radius >= .17 and eigen[0] >= .012 and eigen[0] >= .035 * eigen[-1])
    return info


def register_geometry(source, target, *, manual_marks=None, sampling=None):
    """Return a surface-validated pose; manual marks optionally replace coarse search."""
    report = {"schema_version": 1, "units": "m", "frame": "reference session (ARKit Y-up)",
              "method": "metric shape triples + symmetric trimmed ICP",
              "fit_voxel_m": VOXEL, "validation_distance_m": CHECK_GATE,
              "minimum_bidirectional_surface_overlap": MIN_OVERLAP,
              "maximum_directional_inlier_rmse_m": MAX_INLIER_RMSE, "absolute_accuracy_validated": False,
              "normal_neighborhood": {"neighbor_counts": list(NORMAL_NEIGHBOR_COUNTS),
                                      "max_radius_m": NORMAL_MAX_RADIUS,
                                      "max_principal_spread_m": NORMAL_MAX_SPREAD}}
    if sampling is None:
        sampling = {role: {} for role in ("moving", "reference")}
    report["sampling"] = sampling
    rng = np.random.default_rng(42)
    try:
        seed = None
        if manual_marks is not None:
            report.update(method="operator-paired preview points + symmetric trimmed ICP",
                          pose_search="operator-anchored local refinement only; no global ambiguity search",
                          manual_holdout_radius_m=MANUAL_HOLDOUT_RADIUS)
            seed, manual_info = fit_manual_seed(*manual_marks)
            report["manual_start"] = {**manual_info, "T_target_source": seed.tolist()}
        parts, errors = [], []
        for i, (role, raw) in enumerate((("moving", source), ("reference", target))):
            stats = sampling[role]
            try:
                parts.append(_split(raw, rng, manual_marks[i] if seed is not None else None, stats=stats))
            except ValueError as exc:
                stats["reason"] = str(exc)
                errors.append(f"{role} ({stats.get('capture', role)}): {exc}")
        if errors:
            raise ValueError("; ".join(errors))
        (p, ph, ps), (q, qh, qs) = parts
        a, b = cKDTree(p), cKDTree(q)
        pa, qb = cKDTree(ps), cKDTree(qs)
        report.update(fit_samples=[len(p), len(q)], normal_support_samples=[len(ps), len(qs)])
        source_eval = (a, *_normals(pa, p), ph, *_normals(pa, ph))
        target_eval = (b, *_normals(qb, q), qh, *_normals(qb, qh))
        eligibility = _normal_eligibility(source_eval, target_eval)
        report["normal_eligibility"] = eligibility
        blocked = [f"{name} {info['overlap_ceiling']:.1%}" for name, info in eligibility.items()
                   if info["overlap_ceiling"] < MIN_OVERLAP]
        if blocked:
            raise ValueError(f"Normal eligibility cannot meet {MIN_OVERLAP:.0%} bidirectional surface overlap "
                             f"on withheld samples (ceiling: {', '.join(blocked)}); "
                             "recapture with denser, distinctive shared surfaces")
        center = p.mean(0)
        if seed is None:
            kp, dp = _features(ps, pa, rng)
            kq, dq = _features(qs, qb, rng)
            forward = _hypotheses(kp, dp, kq, dq, rng)
            reverse = _hypotheses(kq, dq, kp, dp, rng)
            poses = np.concatenate((forward, np.linalg.inv(reverse)))
            report.update(feature_samples=[len(kp), len(kq)], consistent_triples=len(poses))
            chosen = _coarse(poses, (p, a), (q, b), center)
            report["coarse_poses"] = len(chosen)
            if not chosen:
                raise ValueError("No geometrically supported coarse pose; insufficient distinctive overlap")
            starts = [T for _, T in chosen]
        else:
            starts = [seed]
        refined = sorted((_icp(T, (p, a), (q, b), center) for T in starts), key=lambda x: x[0])
        fit_score, best = refined[0]
        checks = _validate(best, source_eval, target_eval)
        report.update(fit_clipped_rmse_m=fit_score, validation=checks)
        directions = ("source_to_target", "target_to_source")
        if any(checks[d]["overlap"] < MIN_OVERLAP or checks[d]["inlier_rmse_m"] > MAX_INLIER_RMSE
               for d in directions):
            raise ValueError("Insufficient bidirectional surface overlap on withheld samples")
        if not checks["observable"]:
            raise ValueError("Degenerate overlap: geometry does not constrain all six pose axes")
        if seed is not None:
            residuals = np.linalg.norm(transform_points(best, manual_marks[0]) - manual_marks[1], axis=1)
            report["manual_start"]["refined_pair_residuals_m"] = residuals.tolist()
            if max(residuals) > MANUAL_MAX_EDGE_ERROR:
                raise ValueError("Surface refinement no longer agrees with the manual pairs")
        alternatives = []
        report["alternate_poses"] = alternatives
        for alt_score, alternative in refined[1:]:
            if not _separated(best, alternative, center, .10, 7):
                continue
            other = _validate(alternative, source_eval, target_eval)
            alternatives.append({"fit_clipped_rmse_m": alt_score, "validation": other,
                                 "T_target_source": alternative.tolist()})
            if (all(other[d]["overlap"] >= max(.40, checks[d]["overlap"] - .10) for d in directions)
                    and other["symmetric_clipped_rmse_m"] <= checks["symmetric_clipped_rmse_m"] + .009):
                raise ValueError("Ambiguous geometry: a distinct pose has comparable surface support")
        return {**report, "accepted": True, "T_target_source": best.tolist()}
    except ValueError as exc:
        raise GeometryRejected(str(exc), report) from exc
