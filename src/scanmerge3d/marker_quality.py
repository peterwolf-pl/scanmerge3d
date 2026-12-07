"""Marker quality scoring and status classification (Phase 3.2)."""
from __future__ import annotations

import math
import numpy as np

STATUS_NOT_DETECTED = "Not detected"
STATUS_DETECTED = "Detected"
STATUS_INSUFFICIENT_OBSERVATIONS = "Insufficient observations"
STATUS_WEAK_GEOMETRY = "Weak geometry"
STATUS_READY = "Ready for registration"
STATUS_REJECTED = "Rejected"
STATUS_VALIDATED = "Validated"

ALL_MARKER_STATUSES = (
    STATUS_NOT_DETECTED,
    STATUS_DETECTED,
    STATUS_INSUFFICIENT_OBSERVATIONS,
    STATUS_WEAK_GEOMETRY,
    STATUS_READY,
    STATUS_REJECTED,
    STATUS_VALIDATED,
)


def _camera_baseline(centers: np.ndarray) -> float:
    if len(centers) < 2:
        return 0.0
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    return float(np.max(dists))


def _spatial_distribution(centers: np.ndarray) -> float:
    if len(centers) < 2:
        return 0.0
    centered = centers - centers.mean(axis=0)
    sv = np.linalg.svd(centered, compute_uv=False)
    if len(sv) < 2 or sv[0] <= 1e-6:
        return 0.0
    return float(min(1.0, sv[1] / sv[0]))


def _viewpoint_and_angle(centers: np.ndarray, corners_3d: np.ndarray | None) -> tuple[float | None, float | None]:
    if corners_3d is None or len(centers) == 0:
        return None, None
    center = corners_3d.mean(axis=0)
    v1 = corners_3d[1] - corners_3d[0]
    v2 = corners_3d[3] - corners_3d[0]
    normal = np.cross(v1, v2)
    n_norm = float(np.linalg.norm(normal))
    if n_norm <= 1e-9:
        return None, None
    normal = normal / n_norm

    rays = centers - center[None, :]
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-6
    if not np.any(valid):
        return None, None
    unit_rays = rays[valid] / norms[valid]
    if len(unit_rays) >= 2:
        dots = np.clip(unit_rays @ unit_rays.T, -1.0, 1.0)
        diversity_deg = float(np.degrees(np.arccos(np.min(dots))))
    else:
        diversity_deg = 0.0
    # Viewing angle relative to surface normal (0 = head-on, 90 = grazing edge-on)
    cos_inc = np.clip(np.abs(unit_rays @ normal), 0.0, 1.0)
    mean_angle_deg = float(np.mean(np.degrees(np.arccos(cos_inc))))
    return diversity_deg, mean_angle_deg


def score_marker(
    tag_id: int,
    views: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    size_m: float | None = None,
    corners_3d: np.ndarray | list | None = None,
    reprojection_error_px: float | None = None,
    decision_margins: list[float] | None = None,
    hammings: list[int] | None = None,
    focal_px: float | None = None,
    min_baseline_m: float = 0.08,
    rejection_reason: str | None = None,
    validated: bool = False,
    is_checkpoint: bool = False,
) -> dict:
    """Score a single AprilTag observation set across all 10 Phase 3.2 quality criteria."""
    n_obs = len(views)
    centers = np.array([np.asarray(c, float) for _, _, c in views], dtype=float) if n_obs else np.empty((0, 3))
    c3d = np.asarray(corners_3d, float) if corners_3d is not None else None
    if c3d is not None and c3d.shape != (4, 3):
        c3d = None

    baseline_m = _camera_baseline(centers)
    spatial_dist = _spatial_distribution(centers)
    diversity_deg, viewing_angle_deg = _viewpoint_and_angle(centers, c3d)

    mean_margin = float(np.mean(decision_margins)) if decision_margins else None
    min_margin = float(np.min(decision_margins)) if decision_margins else None
    mean_hamming = float(np.mean(hammings)) if hammings else None
    max_hamming = int(np.max(hammings)) if hammings else None

    size_consistency = None
    if c3d is not None and size_m is not None and math.isfinite(size_m) and size_m > 0:
        edges = np.linalg.norm(c3d - np.roll(c3d, 1, axis=0), axis=1)
        diags = np.linalg.norm(c3d[:2] - c3d[2:], axis=1)
        edge_err = float(np.max(np.abs(edges - size_m)) / size_m)
        diag_err = float(np.max(np.abs(diags - size_m * math.sqrt(2.0))) / (size_m * math.sqrt(2.0)))
        size_consistency = float(max(0.0, 1.0 - max(edge_err, diag_err)))

    est_uncertainty_m = None
    if c3d is not None and len(centers) >= 2 and baseline_m > 1e-4:
        tag_center = c3d.mean(axis=0)
        mean_range = float(np.mean(np.linalg.norm(centers - tag_center[None, :], axis=1)))
        sigma_px = max(0.25, float(reprojection_error_px) if reprojection_error_px is not None else 1.0)
        f_eff = float(focal_px) if focal_px and math.isfinite(focal_px) and focal_px > 10 else 1000.0
        # Analytical triangulation depth-baseline uncertainty indicator (not absolute survey accuracy).
        est_uncertainty_m = float((sigma_px / f_eff) * (mean_range ** 2) / max(baseline_m, 1e-3))

    if n_obs == 0:
        status = STATUS_NOT_DETECTED
    elif rejection_reason is not None:
        r_low = rejection_reason.lower()
        if "three views" in r_low or "insufficient" in r_low and "baseline" not in r_low:
            status = STATUS_INSUFFICIENT_OBSERVATIONS
        elif "baseline" in r_low or "infinity" in r_low:
            status = STATUS_WEAK_GEOMETRY
        else:
            status = STATUS_REJECTED
    elif n_obs == 1:
        status = STATUS_DETECTED
    elif n_obs < 3:
        status = STATUS_INSUFFICIENT_OBSERVATIONS
    elif baseline_m < min_baseline_m or (diversity_deg is not None and diversity_deg < 4.0):
        status = STATUS_WEAK_GEOMETRY
    elif validated:
        status = STATUS_VALIDATED
    else:
        status = STATUS_READY

    # Composite quality score in [0, 100]
    obs_pts = min(1.0, n_obs / 6.0) * 20.0
    base_pts = min(1.0, baseline_m / max(0.25, min_baseline_m * 3.0)) * 20.0
    margin_pts = (min(1.0, max(0.0, mean_margin / 60.0)) * 15.0) if mean_margin is not None else 10.0
    hamming_pen = (float(max_hamming) * 5.0) if max_hamming is not None else 0.0
    reproj_pts = (max(0.0, 1.0 - min(reprojection_error_px, 3.0) / 3.0) * 15.0) if reprojection_error_px is not None else 0.0
    div_pts = (min(1.0, diversity_deg / 30.0) * 10.0) if diversity_deg is not None else 0.0
    angle_pts = (max(0.0, 1.0 - max(0.0, (viewing_angle_deg - 15.0)) / 65.0) * 5.0) if viewing_angle_deg is not None else 0.0
    size_pts = (size_consistency * 10.0) if size_consistency is not None else 0.0
    spatial_pts = spatial_dist * 5.0

    score = max(0.0, min(100.0, obs_pts + base_pts + margin_pts + reproj_pts + div_pts + angle_pts + size_pts + spatial_pts - hamming_pen))
    if status in (STATUS_NOT_DETECTED, STATUS_REJECTED):
        score = min(score, 25.0) if status == STATUS_REJECTED else 0.0

    return {
        "tag_id": int(tag_id),
        "status": status,
        "quality_score": round(score, 2),
        "is_checkpoint": bool(is_checkpoint),
        "observation_count": n_obs,
        "mean_decision_margin": round(mean_margin, 3) if mean_margin is not None else None,
        "min_decision_margin": round(min_margin, 3) if min_margin is not None else None,
        "mean_hamming": round(mean_hamming, 3) if mean_hamming is not None else None,
        "max_hamming": max_hamming,
        "reprojection_error_px": round(float(reprojection_error_px), 4) if reprojection_error_px is not None else None,
        "camera_baseline_m": round(baseline_m, 4),
        "viewpoint_diversity_deg": round(diversity_deg, 2) if diversity_deg is not None else None,
        "mean_viewing_angle_deg": round(viewing_angle_deg, 2) if viewing_angle_deg is not None else None,
        "marker_size_consistency": round(size_consistency, 4) if size_consistency is not None else None,
        "spatial_distribution": round(spatial_dist, 4),
        "estimated_uncertainty_m": round(est_uncertainty_m, 5) if est_uncertainty_m is not None else None,
        "rejection_reason": rejection_reason,
    }
