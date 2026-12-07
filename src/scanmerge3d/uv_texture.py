"""Photographic UV atlas packing, AprilTag masking, and exposure-harmonized baking."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components

_AXES_2D = ((1, 2), (2, 0), (0, 1))


def linear_rgb(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb_u8(linear: np.ndarray) -> np.ndarray:
    c = np.clip(linear, 0.0, 1.0)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055)
    return np.rint(np.clip(s, 0.0, 1.0) * 255.0).astype(np.uint8)


def _chart_assignments(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(fn, axis=1)
    safe_n = fn / np.maximum(norm[:, None], 1e-12)
    dom = np.argmax(np.abs(safe_n), axis=1)
    sign = (safe_n[np.arange(len(faces)), dom] < 0).astype(np.int32)
    buckets = dom.astype(np.int32) * 2 + sign

    n_f = len(faces)
    e0 = np.column_stack([faces[:, 0], faces[:, 1]])
    e1 = np.column_stack([faces[:, 1], faces[:, 2]])
    e2 = np.column_stack([faces[:, 2], faces[:, 0]])
    edges = np.vstack([e0, e1, e2])
    a = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
    b = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
    f_idx = np.tile(np.arange(n_f, dtype=np.int32), 3)
    b_idx = np.tile(buckets, 3)

    order = np.lexsort((f_idx, b, a, b_idx))
    a_s, b_s, f_s, buck_s = a[order], b[order], f_idx[order], b_idx[order]
    same = (a_s[:-1] == a_s[1:]) & (b_s[:-1] == b_s[1:]) & (buck_s[:-1] == buck_s[1:])
    src = f_s[:-1][same]
    dst = f_s[1:][same]
    adj = csr_matrix(
        (np.ones(len(src) * 2, dtype=np.int8),
         (np.concatenate([src, dst]), np.concatenate([dst, src]))),
        shape=(n_f, n_f),
    )
    n_charts, labels = connected_components(adj, directed=False)
    chart_axes = np.zeros(n_charts, dtype=np.int32)
    chart_axes[labels] = dom
    return labels.astype(np.int32), chart_axes


def _pack_shelves(widths_m: np.ndarray, heights_m: np.ndarray, rotated: np.ndarray,
                  px_per_m: float, atlas_size: int, padding: int) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    cw = np.maximum(2, np.ceil(widths_m * px_per_m).astype(np.int32))
    ch = np.maximum(2, np.ceil(heights_m * px_per_m).astype(np.int32))
    if np.any(cw + 2 * padding > atlas_size) or np.any(ch + 2 * padding > atlas_size):
        return False, cw, ch, np.empty((0, 2), dtype=np.int32)
    order = np.argsort(-ch, kind="mergesort")
    pos = np.zeros((len(widths_m), 2), dtype=np.int32)
    x = padding
    y = padding
    shelf_h = 0
    limit = atlas_size - padding
    for idx in order:
        w_i, h_i = int(cw[idx]), int(ch[idx])
        if x + w_i > limit:
            y += shelf_h + padding
            x = padding
            shelf_h = 0
        if y + h_i > limit:
            return False, cw, ch, pos
        pos[idx] = (x, y)
        x += w_i + padding
        if h_i > shelf_h:
            shelf_h = h_i
    return True, cw, ch, pos


def build_uv_atlas(
    vertices: np.ndarray,
    faces: np.ndarray,
    atlas_size: int = 1024,
    padding: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack triangle mesh charts into a [0, 1]^2 UV atlas with unwelded seam vertices."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    if len(faces) == 0 or len(vertices) == 0:
        return vertices.copy(), faces.copy(), np.zeros((len(vertices), 2), dtype=np.float32)

    labels, chart_axes = _chart_assignments(vertices, faces)
    n_charts = int(labels.max()) + 1

    # Gather per-chart unique vertices in original order via sorting (chart, vert)
    cf = np.repeat(labels, 3)
    cv = faces.ravel()
    pairs = cf.astype(np.int64) * len(vertices) + cv.astype(np.int64)
    uniq, inv = np.unique(pairs, return_inverse=True)
    u_chart = (uniq // len(vertices)).astype(np.int32)
    u_vert = (uniq % len(vertices)).astype(np.int32)

    # Project each chart's unique vertices into local 2D plane
    out_uv_raw = np.zeros((len(u_vert), 2), dtype=np.float64)
    c_bounds_min = np.full((n_charts, 2), np.inf, dtype=np.float64)
    c_bounds_max = np.full((n_charts, 2), -np.inf, dtype=np.float64)
    splits = np.searchsorted(u_chart, np.arange(n_charts + 1))

    for ax in range(3):
        i0, i1 = _AXES_2D[ax]
        cids = np.flatnonzero(chart_axes == ax)
        if not len(cids):
            continue
        sel_mask = chart_axes[u_chart] == ax
        pts = vertices[u_vert[sel_mask]]
        out_uv_raw[sel_mask, 0] = pts[:, i0]
        out_uv_raw[sel_mask, 1] = pts[:, i1]

    # Compute chart 2D extents and landscape-orient each chart (w >= h minimizes shelf waste)
    widths_m = np.empty(n_charts, dtype=np.float64)
    heights_m = np.empty(n_charts, dtype=np.float64)
    rotated = np.zeros(n_charts, dtype=bool)
    min_uv = np.zeros((n_charts, 2), dtype=np.float64)
    for c in range(n_charts):
        s, e = int(splits[c]), int(splits[c + 1])
        pts2 = out_uv_raw[s:e]
        lo = pts2.min(axis=0)
        hi = pts2.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
        if span[1] > span[0]:
            pts2[:] = pts2[:, ::-1]
            lo = lo[::-1]
            span = span[::-1]
            rotated[c] = True
        min_uv[c] = lo
        widths_m[c] = span[0]
        heights_m[c] = span[1]

    max_dim = max(float(widths_m.max()), float(heights_m.max()), 1e-6)
    chosen_pad = padding
    hi_scale = (atlas_size - 2 * chosen_pad) / max_dim
    lo_scale = hi_scale * 1e-4

    best = None
    for attempt_pad in (padding, max(2, padding // 2), 1):
        chosen_pad = attempt_pad
        hi_s = (atlas_size - 2 * chosen_pad) / max_dim
        lo_s = hi_s * 1e-4
        ok_lo, _, _, _ = _pack_shelves(widths_m, heights_m, rotated, lo_s, atlas_size, chosen_pad)
        if not ok_lo:
            continue
        best_s = lo_s
        for _ in range(22):
            mid = 0.5 * (lo_s + hi_s)
            ok, _, _, _ = _pack_shelves(widths_m, heights_m, rotated, mid, atlas_size, chosen_pad)
            if ok:
                best_s = mid
                lo_s = mid
            else:
                hi_s = mid
        _, _, _, best_pos = _pack_shelves(widths_m, heights_m, rotated, best_s, atlas_size, chosen_pad)
        best = (best_s, best_pos, chosen_pad)
        break

    if best is None:
        raise ValueError(f"Mesh has too many charts ({n_charts}) to pack into {atlas_size}x{atlas_size} atlas")

    scale, pos, _ = best
    offset_px = pos[u_chart].astype(np.float64) + 0.5
    uv_px = offset_px + (out_uv_raw - min_uv[u_chart]) * scale
    out_uvs = np.clip(uv_px / float(atlas_size), 0.0, 1.0).astype(np.float32)
    out_vertices = vertices[u_vert].copy()
    out_faces = inv.reshape(-1, 3).astype(np.int32)
    return out_vertices, out_faces, out_uvs


def apriltag_mask(folder: Path, width: int, height: int, pad: float = 0.22) -> np.ndarray | None:
    """Return boolean mask (H, W) of pixels covered by detected AprilTags (with padding)."""
    path = folder / "apriltags.json"
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    detections = data.get("detections") or []
    if not detections:
        return None
    src_w = float(data.get("image_width") or width)
    src_h = float(data.get("image_height") or height)
    sx = width / max(src_w, 1.0)
    sy = height / max(src_h, 1.0)
    mask = np.zeros((height, width), dtype=np.uint8)
    any_poly = False
    for det in detections:
        pts = det.get("corners_px")
        if not pts or len(pts) < 3:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        if arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
            continue
        arr[:, 0] *= sx
        arr[:, 1] *= sy
        center = arr.mean(axis=0, keepdims=True)
        expanded = center + (arr - center) * (1.0 + pad)
        poly = np.rint(expanded).astype(np.int32)
        cv2.fillConvexPoly(mask, poly, 1)
        any_poly = True
    return mask.astype(bool) if any_poly else None


def _texel_frame_observations(
    pts: np.ndarray,
    normals: np.ndarray,
    P: np.ndarray,
    T: np.ndarray,
    depth: np.ndarray,
    confidence: np.ndarray,
    rgb: np.ndarray,
    sharpness: float,
    tolerance: float,
    tag_mask: np.ndarray | None,
):
    h, w = rgb.shape[:2]
    dh, dw = depth.shape
    proj = pts @ P[:3, :3].T + P[:3, 3]
    z = proj[:, 2]
    inside = (z > 0.15) & (z < 5.0)
    if not np.any(inside):
        return None
    ids = np.flatnonzero(inside)
    uv = proj[ids, :2] / z[ids, None]
    dxy = (uv + 0.5) * np.array([dw / float(w), dh / float(h)]) - 0.5
    in_img = (
        (uv[:, 0] >= 0.0) & (uv[:, 0] < w - 1.0)
        & (uv[:, 1] >= 0.0) & (uv[:, 1] < h - 1.0)
        & (dxy[:, 0] >= 0.0) & (dxy[:, 0] < dw - 1.0)
        & (dxy[:, 1] >= 0.0) & (dxy[:, 1] < dh - 1.0)
    )
    if not np.any(in_img):
        return None
    ids, uv, dxy, z_sel = ids[in_img], uv[in_img], dxy[in_img], z[ids[in_img]]

    rays = T[:3, 3] - pts[ids]
    r_len = np.maximum(np.linalg.norm(rays, axis=1), 1e-12)
    cosine = np.abs(np.sum(normals[ids] * rays, axis=1)) / r_len
    front = cosine >= 0.35
    if not np.any(front):
        return None
    ids, uv, dxy, z_sel, cosine = ids[front], uv[front], dxy[front], z_sel[front], cosine[front]

    dx0 = np.floor(dxy[:, 0]).astype(np.int32)
    dy0 = np.floor(dxy[:, 1]).astype(np.int32)
    ds = np.column_stack([
        depth[dy0, dx0],
        depth[dy0, dx0 + 1],
        depth[dy0 + 1, dx0],
        depth[dy0 + 1, dx0 + 1],
    ])
    cs = np.column_stack([
        confidence[dy0, dx0],
        confidence[dy0, dx0 + 1],
        confidence[dy0 + 1, dx0],
        confidence[dy0 + 1, dx0 + 1],
    ])
    d_err = np.max(np.abs(ds - z_sel[:, None]), axis=1)
    agree = np.all(np.isfinite(ds) & (ds >= 0.15) & (ds <= 5.0) & (cs == 2), axis=1) & (d_err <= tolerance)
    if not np.any(agree):
        return None
    ids = ids[agree]
    uv = uv[agree]
    z_sel = z_sel[agree]
    cosine = cosine[agree]
    err = d_err[agree]

    ix = np.floor(uv[:, 0]).astype(np.int32)
    iy = np.floor(uv[:, 1]).astype(np.int32)
    ax = uv[:, 0] - ix
    by = uv[:, 1] - iy
    col = (
        linear_rgb(rgb[iy, ix]) * ((1.0 - ax) * (1.0 - by))[:, None]
        + linear_rgb(rgb[iy, ix + 1]) * (ax * (1.0 - by))[:, None]
        + linear_rgb(rgb[iy + 1, ix]) * ((1.0 - ax) * by)[:, None]
        + linear_rgb(rgb[iy + 1, ix + 1]) * (ax * by)[:, None]
    )

    quality = max(0.2, min(1.0, float(sharpness) / 12.0))
    score = (1.0 - (err / tolerance) * 0.75) * (cosine ** 2) * quality / (np.maximum(z_sel, 0.15) ** 2)

    is_masked = np.zeros(len(ids), dtype=bool)
    if tag_mask is not None:
        rx = np.clip(np.rint(uv[:, 0]).astype(np.int32), 0, w - 1)
        ry = np.clip(np.rint(uv[:, 1]).astype(np.int32), 0, h - 1)
        is_masked = tag_mask[ry, rx]

    return ids, col, score, is_masked


def estimate_exposure_gains(
    probe_pts: np.ndarray,
    probe_normals: np.ndarray,
    visible_frames: list,
    tolerance: float,
    load_fn,
    mask_tags: bool,
) -> np.ndarray:
    """Solve ridge-regularized log-exposure gain multipliers across overlapping frames."""
    n_f = len(visible_frames)
    if n_f <= 1 or len(probe_pts) == 0:
        return np.ones(n_f, dtype=np.float64)

    obs_f, obs_k, obs_y, obs_w = [], [], [], []
    for fi, (folder, m, _K, T, P, w, h, snapshots) in enumerate(visible_frames):
        d, conf, rgb = load_fn(folder, m, w, h, snapshots)
        sharp = float(m.get("quality", {}).get("sharpness", 12))
        tmask = apriltag_mask(folder, w, h) if mask_tags else None
        res = _texel_frame_observations(probe_pts, probe_normals, P, T, d, conf, rgb, sharp, tolerance, tmask)
        if res is None:
            continue
        ids, col, score, is_masked = res
        lum = 0.2126 * col[:, 0] + 0.7152 * col[:, 1] + 0.0722 * col[:, 2]
        cmax = np.max(col, axis=1)
        keep = (~is_masked) & (lum >= 0.015) & (cmax <= 0.96) & (score > 0.0)
        if not np.any(keep):
            continue
        obs_f.append(np.full(int(keep.sum()), fi, dtype=np.int32))
        obs_k.append(ids[keep].astype(np.int32))
        obs_y.append(np.log(lum[keep]))
        obs_w.append(np.sqrt(score[keep]))

    if not obs_f:
        return np.ones(n_f, dtype=np.float64)

    of = np.concatenate(obs_f)
    ok = np.concatenate(obs_k)
    oy = np.concatenate(obs_y)
    ow = np.concatenate(obs_w)

    counts = np.bincount(ok, minlength=len(probe_pts))
    shared = counts[ok] >= 2
    if not np.any(shared):
        return np.ones(n_f, dtype=np.float64)
    of, ok, oy, ow = of[shared], ok[shared], oy[shared], ow[shared]

    _, compact_k = np.unique(ok, return_inverse=True)
    n_k = int(compact_k.max()) + 1
    W_k = np.bincount(compact_k, weights=ow, minlength=n_k)
    R_k = np.bincount(compact_k, weights=ow * oy, minlength=n_k)
    y_bar = R_k / np.maximum(W_k, 1e-12)

    X = csr_matrix((ow, (compact_k, of)), shape=(n_k, n_f))
    X_norm = diags(1.0 / np.maximum(W_k, 1e-12)) @ X
    A = np.diag(np.asarray(X.sum(axis=0)).ravel()) - (X.T @ X_norm).toarray()
    b = -np.bincount(of, weights=ow * (oy - y_bar[compact_k]), minlength=n_f)

    nonzero_diag = np.diag(A) > 0
    mean_diag = float(np.mean(np.diag(A)[nonzero_diag])) if np.any(nonzero_diag) else 1.0
    lam = max(1e-2, 1e-3 * mean_diag)
    A += np.eye(n_f) * lam
    log_g = np.linalg.solve(A, b)
    return np.exp(np.clip(log_g, np.log(0.65), np.log(1.5)))


def _rasterize_triangles(uvs: np.ndarray, faces: np.ndarray, atlas_size: int) -> np.ndarray:
    tri_map = np.full((atlas_size, atlas_size), -1, dtype=np.int32)
    if len(faces) == 0:
        return tri_map
    uv_px = uvs * float(atlas_size)
    tri_pts = uv_px[faces]
    pts_fp = np.rint(tri_pts * 16.0).astype(np.int32)
    for fid in range(len(faces)):
        cv2.fillConvexPoly(tri_map, pts_fp[fid], int(fid), lineType=8, shift=4)
    centroids = tri_pts.mean(axis=1)
    cx = np.clip(np.floor(centroids[:, 0]).astype(np.int32), 0, atlas_size - 1)
    cy = np.clip(np.floor(centroids[:, 1]).astype(np.int32), 0, atlas_size - 1)
    miss = tri_map[cy, cx] < 0
    if np.any(miss):
        tri_map[cy[miss], cx[miss]] = np.flatnonzero(miss).astype(np.int32)
    return tri_map


def _dilate_gutter(atlas_rgb: np.ndarray, covered_mask: np.ndarray, valid_surface_mask: np.ndarray,
                   iterations: int = 3) -> np.ndarray:
    """Bleed observed texel colors outward into non-triangle background gutter pixels."""
    out = atlas_rgb.copy()
    filled = covered_mask.copy()
    gutter = ~valid_surface_mask
    h, w = filled.shape
    for _ in range(iterations):
        target = gutter & (~filled)
        if not np.any(target):
            break
        acc = np.zeros((h, w, 3), dtype=np.int32)
        cnt = np.zeros((h, w), dtype=np.int32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y0, y1 = max(0, -dy), h - max(0, dy)
            x0, x1 = max(0, -dx), w - max(0, dx)
            sy0, sy1 = max(0, dy), h - max(0, -dy)
            sx0, sx1 = max(0, dx), w - max(0, -dx)
            m = filled[sy0:sy1, sx0:sx1]
            acc[y0:y1, x0:x1][m] += out[sy0:sy1, sx0:sx1][m]
            cnt[y0:y1, x0:x1][m] += 1
        upd = target & (cnt > 0)
        if not np.any(upd):
            break
        out[upd] = (acc[upd] // cnt[upd, None]).astype(np.uint8)
        filled[upd] = True
    return out


def bake_atlas(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    frames: list,
    tolerance: float = 0.03,
    atlas_size: int = 1024,
    mask_tags: bool = True,
    harmonize: bool = True,
    load_fn=None,
    visible_fn=None,
) -> tuple[bytes, dict]:
    """Bake multi-view exposure-harmonized photographic texture into PNG bytes."""
    if load_fn is None or visible_fn is None:
        from scanmerge3d.appearance import _load_frame_data
        from scanmerge3d.tiles import visible
        if load_fn is None:
            load_fn = lambda folder, m, w, h, snaps: _load_frame_data(folder, m, w, h, snaps)
        if visible_fn is None:
            visible_fn = visible

    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    face_normals = fn / np.maximum(np.linalg.norm(fn, axis=1)[:, None], 1e-12)

    tri_map = _rasterize_triangles(uvs, faces, atlas_size)
    py, px = np.nonzero(tri_map >= 0)
    if len(py) == 0:
        img = np.full((atlas_size, atlas_size, 3), 128, dtype=np.uint8)
        ok, enc = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise ValueError("PNG encoding failed")
        return enc.tobytes(), {"observed_texels": 0, "unobserved_texels": 0, "harmonized_frames": 0}

    tids = tri_map[py, px]
    uv_px = uvs.astype(np.float64) * float(atlas_size)
    A = uv_px[faces[tids, 0]]
    B = uv_px[faces[tids, 1]]
    C = uv_px[faces[tids, 2]]
    P2 = np.column_stack([px.astype(np.float64) + 0.5, py.astype(np.float64) + 0.5])
    e0 = B - A
    e1 = C - A
    e2 = P2 - A
    denom = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    valid_tri = np.abs(denom) > 1e-9
    safe_denom = np.where(valid_tri, denom, 1.0)
    w1 = np.where(valid_tri, (e2[:, 0] * e1[:, 1] - e2[:, 1] * e1[:, 0]) / safe_denom, 1.0 / 3.0)
    w2 = np.where(valid_tri, (e0[:, 0] * e2[:, 1] - e0[:, 1] * e2[:, 0]) / safe_denom, 1.0 / 3.0)
    w0 = 1.0 - w1 - w2
    w0 = np.clip(w0, 0.0, 1.0)
    w1 = np.clip(w1, 0.0, 1.0)
    w2 = np.clip(w2, 0.0, 1.0)
    wsum = np.maximum(w0 + w1 + w2, 1e-12)
    w0 /= wsum
    w1 /= wsum
    w2 /= wsum

    texel_pts = (
        w0[:, None] * vertices[faces[tids, 0]]
        + w1[:, None] * vertices[faces[tids, 1]]
        + w2[:, None] * vertices[faces[tids, 2]]
    )
    texel_normals = face_normals[tids]

    lower = vertices.min(0)
    upper = vertices.max(0)
    from scanmerge3d.spatial_index import index_frames_to_aabbs
    cand_indices = index_frames_to_aabbs(frames, [(lower, upper)], tolerance, visible_fn)[0]
    visible_frames = [frames[i] for i in cand_indices]

    gains = np.ones(len(visible_frames), dtype=np.float64)
    if harmonize and len(visible_frames) > 1:
        stride = max(1, len(texel_pts) // 12000)
        gains = estimate_exposure_gains(
            texel_pts[::stride],
            texel_normals[::stride],
            visible_frames,
            tolerance,
            load_fn,
            mask_tags,
        )

    nt = len(texel_pts)
    unmasked_w = np.zeros(nt, dtype=np.float64)
    unmasked_c = np.zeros((nt, 3), dtype=np.float64)
    masked_w = np.zeros(nt, dtype=np.float64)
    masked_c = np.zeros((nt, 3), dtype=np.float64)
    unmasked_best_frame = np.full(nt, -1, dtype=np.int32)
    unmasked_best_score = np.zeros(nt, dtype=np.float64)
    masked_best_frame = np.full(nt, -1, dtype=np.int32)
    masked_best_score = np.zeros(nt, dtype=np.float64)

    frame_lookup = {id(fr): idx for idx, fr in enumerate(frames)}
    for vi, fr in enumerate(visible_frames):
        folder, m, _K, T, P, w, h, snapshots = fr
        d, conf, rgb = load_fn(folder, m, w, h, snapshots)
        sharp = float(m.get("quality", {}).get("sharpness", 12))
        if not np.isfinite(sharp) or sharp < 0:
            raise ValueError("Invalid sharpness")
        tmask = apriltag_mask(folder, w, h) if mask_tags else None
        res = _texel_frame_observations(texel_pts, texel_normals, P, T, d, conf, rgb, sharp, tolerance, tmask)
        if res is None:
            continue
        ids, col, score, is_masked = res
        col = col * gains[vi]
        weight = score ** 3
        orig_fi = frame_lookup[id(fr)]

        um = ~is_masked
        if np.any(um):
            uids = ids[um]
            us = score[um]
            uw = weight[um]
            unmasked_w[uids] += uw
            unmasked_c[uids] += col[um] * uw[:, None]
            better = us > unmasked_best_score[uids]
            if np.any(better):
                bids = uids[better]
                unmasked_best_score[bids] = us[better]
                unmasked_best_frame[bids] = orig_fi

        if np.any(is_masked):
            mids = ids[is_masked]
            ms = score[is_masked]
            mw = weight[is_masked]
            masked_w[mids] += mw
            masked_c[mids] += col[is_masked] * mw[:, None]
            better = ms > masked_best_score[mids]
            if np.any(better):
                bids = mids[better]
                masked_best_score[bids] = ms[better]
                masked_best_frame[bids] = orig_fi

    has_u = unmasked_w > 0.0
    has_m = (~has_u) & (masked_w > 0.0)
    obs = has_u | has_m

    atlas_rgb = np.full((atlas_size, atlas_size, 3), 128, dtype=np.uint8)
    if np.any(has_u):
        atlas_rgb[py[has_u], px[has_u]] = srgb_u8(unmasked_c[has_u] / unmasked_w[has_u, None])
    if np.any(has_m):
        atlas_rgb[py[has_m], px[has_m]] = srgb_u8(masked_c[has_m] / masked_w[has_m, None])

    covered_mask = np.zeros((atlas_size, atlas_size), dtype=bool)
    covered_mask[py[obs], px[obs]] = True
    atlas_rgb = _dilate_gutter(atlas_rgb, covered_mask, tri_map >= 0, iterations=3)

    ok, enc = cv2.imencode(".png", atlas_rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("PNG encoding failed")

    # Derive per-vertex selected frame index from dominant frame of each triangle's observed texels
    selected = np.full(len(vertices), -1, dtype=np.int32)
    tri_best_score = np.zeros(len(faces), dtype=np.float64)
    tri_best_frame = np.full(len(faces), -1, dtype=np.int32)
    texel_frame = np.where(has_u, unmasked_best_frame, np.where(has_m, masked_best_frame, -1))
    texel_score = np.where(has_u, unmasked_best_score, np.where(has_m, masked_best_score, 0.0))
    obs_idx = np.flatnonzero(obs)
    if len(obs_idx):
        # Assign strongest observed texel's frame to its triangle, then to triangle's vertices
        order = np.argsort(texel_score[obs_idx])
        s_idx = obs_idx[order]
        s_tids = tids[s_idx]
        tri_best_score[s_tids] = texel_score[s_idx]
        tri_best_frame[s_tids] = texel_frame[s_idx]
        vert_score = np.zeros(len(vertices), dtype=np.float64)
        valid_f = np.flatnonzero(tri_best_frame >= 0)
        for corner in range(3):
            vids = faces[valid_f, corner]
            sc = tri_best_score[valid_f]
            fr = tri_best_frame[valid_f]
            vo = np.argsort(sc)
            vids_s, sc_s, fr_s = vids[vo], sc[vo], fr[vo]
            keep = sc_s > vert_score[vids_s]
            selected[vids_s[keep]] = fr_s[keep]

    stats = {
        "observed_texels": int(np.count_nonzero(obs)),
        "unobserved_texels": int(nt - np.count_nonzero(obs)),
        "harmonized_frames": len(visible_frames),
        "selected": selected,
    }
    return enc.tobytes(), stats
