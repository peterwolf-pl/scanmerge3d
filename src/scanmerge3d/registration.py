"""Metric rigid registration using ordered 3D AprilTag corners."""
from itertools import combinations
import numpy as np


def transform_points(T, points):
    p = np.asarray(points, dtype=float)
    return p @ T[:3, :3].T + T[:3, 3]


def rigid_fit(source, target):
    a, b = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 3:
        raise ValueError('Expected matching Nx3 arrays with N >= 3')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Non-finite coordinates')
    ac, bc = a - a.mean(0), b - b.mean(0)
    if min(np.linalg.matrix_rank(ac), np.linalg.matrix_rank(bc)) < 2:
        raise ValueError('Degenerate correspondences')
    u, _, vt = np.linalg.svd(ac.T @ bc)
    d = np.eye(3)
    d[-1, -1] = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ d @ u.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, b.mean(0) - R @ a.mean(0)
    return T


def _corners(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (4, 3) or not np.isfinite(p).all():
        raise ValueError('Each tag requires four finite ordered 3D corners')
    if np.linalg.matrix_rank(p - p.mean(0)) < 2:
        raise ValueError('Degenerate marker corners')
    return p


def align_tags(source, target, threshold_m=0.015, min_inliers=3, max_trials=512):
    """Return T_target_source; reject outliers by whole tag, not individual corner.

    Inputs map matching tag IDs to four ordered corners in metric coordinates.
    This is coarse registration, not a global pose graph or an accuracy claim.
    """
    if not np.isfinite(threshold_m) or threshold_m <= 0 or min_inliers < 2 or max_trials < 1:
        raise ValueError('Invalid registration settings')
    ids = sorted(set(source) & set(target))
    if len(ids) < min_inliers:
        raise ValueError('Not enough shared tags')
    a = np.stack([_corners(source[k]) for k in ids])
    b = np.stack([_corners(target[k]) for k in ids])
    def fit(ix):
        return rigid_fit(a[ix].reshape(-1, 3), b[ix].reshape(-1, 3))
    def residual(T):
        return np.sqrt(np.mean(np.sum((transform_points(T, a) - b)**2, axis=2), axis=1))
    n = len(ids)
    pairs = list(combinations(range(n), 2))
    if len(pairs) > max_trials:
        rng = np.random.default_rng(42)
        pairs = [pairs[i] for i in rng.choice(len(pairs), max_trials, replace=False)]
    best = None
    candidates = [list(pair) for pair in pairs]
    if n >= min_inliers and n <= 12:
        candidates.append(list(range(n)))
    if 3 <= n <= 8:
        candidates.extend(list(tri) for tri in combinations(range(n), 3))
    for subset in candidates:
        T = fit(subset)
        r = residual(T)
        mask = r <= threshold_m
        score = (int(mask.sum()), -float(np.sum(np.minimum(r, threshold_m)**2)))
        if best is None or score > best[0]:
            best = (score, mask)
    if best[0][0] < min_inliers:
        raise ValueError('Insufficient consistent tags')
    mask = best[1]
    for _ in range(10):
        T = fit(mask)
        r = residual(T)
        next_mask = r <= threshold_m
        if int(next_mask.sum()) < min_inliers:
            raise ValueError('Registration lost consensus')
        if np.array_equal(mask, next_mask):
            break
        mask = next_mask
    else:
        raise ValueError('Registration consensus did not stabilize')
    return {'T_target_source': T.tolist(), 'inlier_ids': [k for k, keep in zip(ids, mask) if keep],
            'rejected_ids': [k for k, keep in zip(ids, mask) if not keep],
            'tag_rmse_m': dict(zip(ids, map(float, r))),
            'inlier_rmse_m': float(np.sqrt(np.mean(r[mask]**2)))}
