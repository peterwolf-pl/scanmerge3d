"""Photographic UV atlas packing, bounded block-based baking, AprilTag masking, and quality harmonization."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time
from uuid import uuid4

import cv2
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components

from .spatial_index import AABBTree, index_frames_to_aabbs

_AXES_2D = ((1, 2), (2, 0), (0, 1))

TAG_MASK_MODES = ("archival", "prefer_clean", "strict_clean")
VALID_BLOCK_SIZES = (128, 256, 512)


class BakingCancelledError(RuntimeError):
    """Raised when progressive UV texture baking is cancelled cleanly."""


def normalize_tag_mask_mode(mode: str | bool | None = None, *, mask_tags: bool | None = None) -> str:
    """Resolve explicit AprilTag masking mode with migration from legacy boolean `mask_tags`.

    Modes:
    - 'archival': preserve original marker appearance.
    - 'prefer_clean': prefer unmarked observations; permit marked pixels only as fallback.
    - 'strict_clean': exclude all detected marker pixels; track missing coverage cleanly.
    """
    if isinstance(mode, bool):
        return "prefer_clean" if mode else "archival"
    if mode is not None:
        norm = str(mode).strip().lower().replace("-", "_").replace(" ", "_")
        if norm in TAG_MASK_MODES:
            return norm
        raise ValueError(f"Invalid tag_mask_mode {mode!r}; expected one of {TAG_MASK_MODES}")
    if mask_tags is not None:
        return "prefer_clean" if bool(mask_tags) else "archival"
    return "prefer_clean"


class BoundedFrameCache:
    """LRU cache bounded by both frame count and total decoded buffer bytes."""

    def __init__(self, max_items: int = 24, max_bytes: int = 256 * 1024 * 1024):
        self.max_items = max(1, int(max_items))
        self.max_bytes = max(1024 * 1024, int(max_bytes))
        self._items: OrderedDict[object, tuple[tuple, int]] = OrderedDict()
        self.current_bytes = 0
        self.peak_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._reusable_luma: np.ndarray | None = None

    @staticmethod
    def _entry_bytes(val: tuple) -> int:
        total = 0
        for arr in val:
            if hasattr(arr, "nbytes"):
                total += int(arr.nbytes)
        return total

    def get(self, key: object):
        item = self._items.get(key)
        if item is None:
            self.misses += 1
            return None
        self.hits += 1
        self._items.move_to_end(key)
        return item[0]

    def put(self, key: object, val: tuple) -> None:
        size = self._entry_bytes(val)
        if key in self._items:
            _, old_sz = self._items.pop(key)
            self.current_bytes -= old_sz
        while self._items and (len(self._items) >= self.max_items or self.current_bytes + size > self.max_bytes):
            _, (_, ev_sz) = self._items.popitem(last=False)
            self.current_bytes -= ev_sz
            self.evictions += 1
        self._items[key] = (val, size)
        self.current_bytes += size
        if self.current_bytes > self.peak_bytes:
            self.peak_bytes = self.current_bytes

    def acquire_scratch_f32(self, shape: tuple[int, ...]) -> np.ndarray:
        """Reuse a float32 buffer across frames when dimensions match to minimize churn."""
        if self._reusable_luma is not None and self._reusable_luma.shape == shape and self._reusable_luma.dtype == np.float32:
            return self._reusable_luma
        buf = np.empty(shape, dtype=np.float32)
        self._reusable_luma = buf
        return buf

    def clear(self) -> None:
        self._items.clear()
        self.current_bytes = 0
        self._reusable_luma = None

    def stats(self) -> dict:
        return {
            "cached_frames": len(self._items),
            "current_bytes": int(self.current_bytes),
            "peak_bytes": int(self.peak_bytes),
            "max_items": int(self.max_items),
            "max_bytes": int(self.max_bytes),
            "hits": int(self.hits),
            "misses": int(self.misses),
            "evictions": int(self.evictions),
        }


def schedule_atlas_config(
    requested_atlas_size: int = 1024,
    block_size: int = 256,
    *,
    available_memory_bytes: int | None = None,
    validated_bounded_baking: bool = False,
    allow_8192: bool = False,
) -> dict:
    """Schedule atlas size, block size, and bounded cache limits from available memory.

    8192x8192 atlases are explicitly disallowed until bounded-memory baking is validated
    (`validated_bounded_baking=True` and `allow_8192=True`).
    """
    req_atlas = int(requested_atlas_size)
    bs = int(block_size)
    if req_atlas < 128 or req_atlas > 8192:
        raise ValueError(f"Unsupported atlas_size {req_atlas}; expected 128..8192")
    if bs not in VALID_BLOCK_SIZES:
        raise ValueError(f"Invalid block_size {bs}; expected one of {VALID_BLOCK_SIZES}")

    if req_atlas > 4096 and not (validated_bounded_baking and allow_8192):
        raise ValueError(
            "8192x8192 atlases are disabled until bounded-memory block baking is explicitly validated "
            "(pass validated_bounded_baking=True and allow_8192=True)."
        )

    avail = available_memory_bytes
    if avail is None:
        try:
            import os
            pages = os.sysconf("SC_AVPHYS_PAGES")
            pgsize = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(pgsize, int) and pages > 0:
                avail = pages * pgsize
            # On macOS, SC_AVPHYS_PAGES excludes inactive/reclaimable file-cache pages;
            # consider total physical RAM when computing the bounded frame cache budget.
            if platform.system() == "Darwin":
                phys_pages = os.sysconf("SC_PHYS_PAGES")
                if isinstance(phys_pages, int) and isinstance(pgsize, int) and phys_pages > 0:
                    avail = max(avail or 0, int(phys_pages * pgsize * 0.5))
        except (OSError, ValueError, AttributeError):
            avail = None

    effective_atlas = req_atlas
    effective_block = min(bs, effective_atlas) if effective_atlas < bs else bs
    if effective_block not in VALID_BLOCK_SIZES and effective_atlas >= 128:
        effective_block = 128

    downscaled = False
    reasons: list[str] = []
    if avail is not None:
        # Rough upper bound for tri_map(int32) + atlas_rgb(uint8*3) + block f32 workspace
        def _est_bytes(asz: int, bsz: int) -> int:
            return (asz * asz * 8) + (bsz * bsz * 44) + (64 * 1024 * 1024)

        while effective_atlas > 512 and _est_bytes(effective_atlas, effective_block) > int(avail * 0.45):
            if effective_block > 128:
                effective_block = 256 if effective_block == 512 else 128
            else:
                effective_atlas //= 2
            downscaled = True
        if downscaled:
            reasons.append(f"Adjusted atlas={effective_atlas}, block={effective_block} for available RAM budget")

    cache_budget_bytes = int(min(1536 * 1024 * 1024, max(48 * 1024 * 1024, (avail or 2 * 1024**3) * 0.20)))
    cache_items = max(32, min(256, cache_budget_bytes // (4 * 1024 * 1024)))
    return {
        "requested_atlas_size": req_atlas,
        "atlas_size": int(effective_atlas),
        "block_size": int(min(effective_block, effective_atlas) if effective_atlas in VALID_BLOCK_SIZES else effective_block),
        "cache_max_bytes": cache_budget_bytes,
        "cache_max_items": cache_items,
        "downscaled_for_memory": downscaled,
        "reasons": reasons,
    }


def linear_rgb(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32, copy=False)


_SRGB_TO_LINEAR_LUT = linear_rgb(np.arange(256, dtype=np.uint8))


def srgb_u8(linear: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(linear, dtype=np.float32), 0.0, 1.0)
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

    cf = np.repeat(labels, 3)
    cv = faces.ravel()
    pairs = cf.astype(np.int64) * len(vertices) + cv.astype(np.int64)
    uniq, inv = np.unique(pairs, return_inverse=True)
    u_chart = (uniq // len(vertices)).astype(np.int32)
    u_vert = (uniq % len(vertices)).astype(np.int32)

    out_uv_raw = np.zeros((len(u_vert), 2), dtype=np.float64)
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
        if arr.ndim != 2 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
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
    P32 = np.asarray(P, dtype=np.float32)
    pts32 = np.asarray(pts, dtype=np.float32)
    z = pts32 @ P32[2, :3] + P32[2, 3]
    inside = (z > np.float32(0.15)) & (z < np.float32(5.0))
    if not np.any(inside):
        return None
    ids = np.flatnonzero(inside)
    pts_sel = pts32[ids]
    z_sel = z[ids]
    inv_z = np.float32(1.0) / z_sel
    uv0 = (pts_sel @ P32[0, :3] + P32[0, 3]) * inv_z
    uv1 = (pts_sel @ P32[1, :3] + P32[1, 3]) * inv_z
    sx_d = np.float32(dw / float(w))
    sy_d = np.float32(dh / float(h))
    dxy0 = (uv0 + np.float32(0.5)) * sx_d - np.float32(0.5)
    dxy1 = (uv1 + np.float32(0.5)) * sy_d - np.float32(0.5)
    in_img = (
        (uv0 >= 0.0) & (uv0 < w - 1.0)
        & (uv1 >= 0.0) & (uv1 < h - 1.0)
        & (dxy0 >= 0.0) & (dxy0 < dw - 1.0)
        & (dxy1 >= 0.0) & (dxy1 < dh - 1.0)
    )
    if not np.any(in_img):
        return None
    ids = ids[in_img]
    uv = np.column_stack((uv0[in_img], uv1[in_img]))
    dxy0 = dxy0[in_img]
    dxy1 = dxy1[in_img]
    z_sel = z_sel[in_img]

    cam_pos = np.asarray(T[:3, 3], dtype=np.float32)
    rays = cam_pos - pts32[ids]
    r_len = np.maximum(np.sqrt(np.sum(rays * rays, axis=1)), np.float32(1e-12))
    nrm32 = np.asarray(normals, dtype=np.float32)
    cosine = np.abs(np.sum(nrm32[ids] * rays, axis=1)) / r_len
    front = cosine >= np.float32(0.35)
    if not np.any(front):
        return None
    ids = ids[front]
    uv = uv[front]
    dxy0 = dxy0[front]
    dxy1 = dxy1[front]
    z_sel = z_sel[front]
    cosine = cosine[front]

    dx0 = dxy0.astype(np.int32)
    dy0 = dxy1.astype(np.int32)
    d00 = depth[dy0, dx0]
    d01 = depth[dy0, dx0 + 1]
    d10 = depth[dy0 + 1, dx0]
    d11 = depth[dy0 + 1, dx0 + 1]
    c_ok = (confidence[dy0, dx0] == 2) & (confidence[dy0, dx0 + 1] == 2) & (confidence[dy0 + 1, dx0] == 2) & (confidence[dy0 + 1, dx0 + 1] == 2)
    d_min = np.minimum(np.minimum(d00, d01), np.minimum(d10, d11))
    d_max = np.maximum(np.maximum(d00, d01), np.maximum(d10, d11))
    d_err = np.maximum(np.abs(d_min - z_sel), np.abs(d_max - z_sel))
    d_jump = d_max - d_min
    agree = (
        c_ok
        & np.isfinite(d_min) & np.isfinite(d_max)
        & (d_min >= np.float32(0.15)) & (d_max <= np.float32(5.0))
        & (d_err <= np.float32(tolerance))
        & (d_jump <= np.float32(max(0.06, 2.5 * tolerance)))
    )
    if not np.any(agree):
        return None
    ids = ids[agree]
    uv = uv[agree]
    z_sel = z_sel[agree]
    cosine = cosine[agree]
    err = d_err[agree]

    ix = uv[:, 0].astype(np.int32)
    iy = uv[:, 1].astype(np.int32)
    ax = uv[:, 0] - ix
    by = uv[:, 1] - iy
    oma = np.float32(1.0) - ax
    omb = np.float32(1.0) - by
    if rgb.dtype == np.uint8:
        c00 = _SRGB_TO_LINEAR_LUT[rgb[iy, ix]]
        c10 = _SRGB_TO_LINEAR_LUT[rgb[iy, ix + 1]]
        c01 = _SRGB_TO_LINEAR_LUT[rgb[iy + 1, ix]]
        c11 = _SRGB_TO_LINEAR_LUT[rgb[iy + 1, ix + 1]]
    else:
        c00 = linear_rgb(rgb[iy, ix])
        c10 = linear_rgb(rgb[iy, ix + 1])
        c01 = linear_rgb(rgb[iy + 1, ix])
        c11 = linear_rgb(rgb[iy + 1, ix + 1])
    col = (
        c00 * (oma * omb)[:, None]
        + c10 * (ax * omb)[:, None]
        + c01 * (oma * by)[:, None]
        + c11 * (ax * by)[:, None]
    )

    quality = np.float32(max(0.2, min(1.0, float(sharpness) / 12.0)))
    edge_x = np.minimum(uv[:, 0], np.float32(w - 1.0) - uv[:, 0]) / np.float32(max(1.0, 0.08 * w))
    edge_y = np.minimum(uv[:, 1], np.float32(h - 1.0) - uv[:, 1]) / np.float32(max(1.0, 0.08 * h))
    border_w = np.clip(np.minimum(edge_x, edge_y), np.float32(0.25), np.float32(1.0))
    z_safe = np.maximum(z_sel, np.float32(0.15))
    score = (
        (np.float32(1.0) - (err / np.float32(tolerance)) * np.float32(0.75))
        * (cosine * cosine)
        * quality
        * border_w
        / (z_safe * z_safe)
    )

    is_masked = np.zeros(len(ids), dtype=bool)
    if tag_mask is not None:
        rx = np.clip(np.rint(uv[:, 0]).astype(np.int32), 0, w - 1)
        ry = np.clip(np.rint(uv[:, 1]).astype(np.int32), 0, h - 1)
        is_masked = tag_mask[ry, rx]

    return ids, col, score, is_masked


def _get_tag_mask(folder: Path, width: int, height: int, mask_cache: dict[tuple[Path, int, int], np.ndarray | None] | None) -> np.ndarray | None:
    if mask_cache is None:
        return apriltag_mask(folder, width, height)
    key = (folder, width, height)
    if key in mask_cache:
        return mask_cache[key]
    mask = apriltag_mask(folder, width, height)
    mask_cache[key] = mask
    return mask


def _solve_exposure_and_wb(
    probe_pts: np.ndarray,
    probe_normals: np.ndarray,
    visible_frames: list,
    tolerance: float,
    load_fn,
    *,
    tag_mask_mode: str,
    harmonize: bool,
    white_balance: bool,
    mask_cache: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass probe observation collection for exposure and white-balance gains."""
    n_f = len(visible_frames)
    gains = np.ones(n_f, dtype=np.float64)
    wb_gains = np.ones((n_f, 3), dtype=np.float32)
    if n_f <= 1 or len(probe_pts) == 0 or (not harmonize and not white_balance):
        return gains, wb_gains

    use_mask = tag_mask_mode != "archival"
    obs_f, obs_k, obs_col, obs_w = [], [], [], []
    for fi, (folder, m, _K, T, P, w, h, snapshots) in enumerate(visible_frames):
        d, conf, rgb = load_fn(folder, m, w, h, snapshots)
        sharp = float(m.get("quality", {}).get("sharpness", 12))
        tmask = _get_tag_mask(folder, w, h, mask_cache) if use_mask else None
        res = _texel_frame_observations(probe_pts, probe_normals, P, T, d, conf, rgb, sharp, tolerance, tmask)
        if res is None:
            continue
        ids, col, score, is_masked = res
        keep = (~is_masked) & (score > 0.0)
        if not np.any(keep):
            continue
        obs_f.append(np.full(int(keep.sum()), fi, dtype=np.int32))
        obs_k.append(ids[keep].astype(np.int32))
        obs_col.append(col[keep])
        obs_w.append(np.sqrt(score[keep].astype(np.float64)))

    if not obs_f:
        return gains, wb_gains

    of_all = np.concatenate(obs_f)
    ok_all = np.concatenate(obs_k)
    col_all = np.concatenate(obs_col)
    ow_all = np.concatenate(obs_w)

    if harmonize:
        lum = 0.2126 * col_all[:, 0] + 0.7152 * col_all[:, 1] + 0.0722 * col_all[:, 2]
        cmax = np.max(col_all, axis=1)
        keep_e = (lum >= 0.015) & (cmax <= 0.96)
        if np.any(keep_e):
            of, ok, oy, ow = of_all[keep_e], ok_all[keep_e], np.log(lum[keep_e].astype(np.float64)), ow_all[keep_e]
            counts = np.bincount(ok, minlength=len(probe_pts))
            shared = counts[ok] >= 2
            if np.any(shared):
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
                A += np.eye(n_f) * max(1e-2, 1e-3 * mean_diag)
                gains = np.exp(np.clip(np.linalg.solve(A, b), np.log(0.65), np.log(1.5)))

    if white_balance:
        col_adj = col_all * gains[of_all, None].astype(np.float32)
        cmin = np.min(col_adj, axis=1)
        cmax = np.max(col_adj, axis=1)
        keep_w = (cmin >= 0.02) & (cmax <= 0.94)
        if np.any(keep_w):
            of, ok, oy, ow = of_all[keep_w], ok_all[keep_w], np.log(col_adj[keep_w].astype(np.float64)), ow_all[keep_w]
            counts = np.bincount(ok, minlength=len(probe_pts))
            shared = counts[ok] >= 2
            if np.any(shared):
                of, ok, oy, ow = of[shared], ok[shared], oy[shared], ow[shared]
                _, compact_k = np.unique(ok, return_inverse=True)
                n_k = int(compact_k.max()) + 1
                W_k = np.bincount(compact_k, weights=ow, minlength=n_k)
                X = csr_matrix((ow, (compact_k, of)), shape=(n_k, n_f))
                X_norm = diags(1.0 / np.maximum(W_k, 1e-12)) @ X
                A_base = np.diag(np.asarray(X.sum(axis=0)).ravel()) - (X.T @ X_norm).toarray()
                nonzero_diag = np.diag(A_base) > 0
                mean_diag = float(np.mean(np.diag(A_base)[nonzero_diag])) if np.any(nonzero_diag) else 1.0
                A = A_base + np.eye(n_f) * max(5e-2, 5e-3 * mean_diag)
                wbg = np.ones((n_f, 3), dtype=np.float64)
                for ch in range(3):
                    R_k = np.bincount(compact_k, weights=ow * oy[:, ch], minlength=n_k)
                    y_bar = R_k / np.maximum(W_k, 1e-12)
                    b = -np.bincount(of, weights=ow * (oy[:, ch] - y_bar[compact_k]), minlength=n_f)
                    wbg[:, ch] = np.exp(np.clip(np.linalg.solve(A, b), np.log(0.80), np.log(1.25)))
                lum_g = 0.2126 * wbg[:, 0] + 0.7152 * wbg[:, 1] + 0.0722 * wbg[:, 2]
                wbg /= np.maximum(lum_g[:, None], 1e-6)
                wb_gains = wbg.astype(np.float32)

    return gains, wb_gains


def estimate_exposure_gains(
    probe_pts: np.ndarray,
    probe_normals: np.ndarray,
    visible_frames: list,
    tolerance: float,
    load_fn,
    mask_tags: bool = True,
    *,
    tag_mask_mode: str | None = None,
) -> np.ndarray:
    """Solve ridge-regularized log-exposure gain multipliers across overlapping frames."""
    n_f = len(visible_frames)
    if n_f <= 1 or len(probe_pts) == 0:
        return np.ones(n_f, dtype=np.float64)

    eff_mode = normalize_tag_mask_mode(tag_mask_mode, mask_tags=mask_tags)
    use_mask = eff_mode != "archival"

    obs_f, obs_k, obs_y, obs_w = [], [], [], []
    for fi, (folder, m, _K, T, P, w, h, snapshots) in enumerate(visible_frames):
        d, conf, rgb = load_fn(folder, m, w, h, snapshots)
        sharp = float(m.get("quality", {}).get("sharpness", 12))
        tmask = apriltag_mask(folder, w, h) if use_mask else None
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
        obs_y.append(np.log(lum[keep].astype(np.float64)))
        obs_w.append(np.sqrt(score[keep].astype(np.float64)))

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


def estimate_white_balance_gains(
    probe_pts: np.ndarray,
    probe_normals: np.ndarray,
    visible_frames: list,
    tolerance: float,
    load_fn,
    mask_tags: bool = True,
    *,
    tag_mask_mode: str | None = None,
    exposure_gains: np.ndarray | None = None,
) -> np.ndarray:
    """Solve bounded diagonal RGB white-balance gains across overlapping views.

    Preserves neutral luminance per frame while aligning R/G/B chromatic ratios
    so slight camera AWB drift across scans does not induce seams.
    """
    n_f = len(visible_frames)
    if n_f <= 1 or len(probe_pts) == 0:
        return np.ones((n_f, 3), dtype=np.float32)

    eff_mode = normalize_tag_mask_mode(tag_mask_mode, mask_tags=mask_tags)
    use_mask = eff_mode != "archival"
    exp_g = np.ones(n_f, dtype=np.float64) if exposure_gains is None else np.asarray(exposure_gains, dtype=np.float64)

    obs_f, obs_k, obs_rgb, obs_w = [], [], [], []
    for fi, (folder, m, _K, T, P, w, h, snapshots) in enumerate(visible_frames):
        d, conf, rgb = load_fn(folder, m, w, h, snapshots)
        sharp = float(m.get("quality", {}).get("sharpness", 12))
        tmask = apriltag_mask(folder, w, h) if use_mask else None
        res = _texel_frame_observations(probe_pts, probe_normals, P, T, d, conf, rgb, sharp, tolerance, tmask)
        if res is None:
            continue
        ids, col, score, is_masked = res
        col_adj = col * float(exp_g[fi])
        cmin = np.min(col_adj, axis=1)
        cmax = np.max(col_adj, axis=1)
        keep = (~is_masked) & (cmin >= 0.02) & (cmax <= 0.94) & (score > 0.0)
        if not np.any(keep):
            continue
        obs_f.append(np.full(int(keep.sum()), fi, dtype=np.int32))
        obs_k.append(ids[keep].astype(np.int32))
        obs_rgb.append(np.log(col_adj[keep].astype(np.float64)))
        obs_w.append(np.sqrt(score[keep].astype(np.float64)))

    if not obs_f:
        return np.ones((n_f, 3), dtype=np.float32)

    of = np.concatenate(obs_f)
    ok = np.concatenate(obs_k)
    oy = np.concatenate(obs_rgb)
    ow = np.concatenate(obs_w)

    counts = np.bincount(ok, minlength=len(probe_pts))
    shared = counts[ok] >= 2
    if not np.any(shared):
        return np.ones((n_f, 3), dtype=np.float32)
    of, ok, oy, ow = of[shared], ok[shared], oy[shared], ow[shared]

    _, compact_k = np.unique(ok, return_inverse=True)
    n_k = int(compact_k.max()) + 1
    W_k = np.bincount(compact_k, weights=ow, minlength=n_k)
    X = csr_matrix((ow, (compact_k, of)), shape=(n_k, n_f))
    X_norm = diags(1.0 / np.maximum(W_k, 1e-12)) @ X
    A_base = np.diag(np.asarray(X.sum(axis=0)).ravel()) - (X.T @ X_norm).toarray()
    nonzero_diag = np.diag(A_base) > 0
    mean_diag = float(np.mean(np.diag(A_base)[nonzero_diag])) if np.any(nonzero_diag) else 1.0
    A = A_base + np.eye(n_f) * max(5e-2, 5e-3 * mean_diag)

    gains = np.ones((n_f, 3), dtype=np.float64)
    for ch in range(3):
        R_k = np.bincount(compact_k, weights=ow * oy[:, ch], minlength=n_k)
        y_bar = R_k / np.maximum(W_k, 1e-12)
        b = -np.bincount(of, weights=ow * (oy[:, ch] - y_bar[compact_k]), minlength=n_f)
        log_c = np.linalg.solve(A, b)
        gains[:, ch] = np.exp(np.clip(log_c, np.log(0.80), np.log(1.25)))

    # Renormalize channel triplets per frame so exposure gain owns overall brightness
    lum_g = 0.2126 * gains[:, 0] + 0.7152 * gains[:, 1] + 0.0722 * gains[:, 2]
    gains /= np.maximum(lum_g[:, None], 1e-6)
    return gains.astype(np.float32)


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
    """Bleed observed texel colors outward ONLY into non-triangle background gutter pixels.

    Strictly preserves unobserved or strict-clean masked surface texels inside `valid_surface_mask`.
    """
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
            acc[y0:y1, x0:x1] += out[sy0:sy1, sx0:sx1] * m[:, :, None]
            cnt[y0:y1, x0:x1] += m
        upd = target & (cnt > 0)
        if not np.any(upd):
            break
        out[upd] = (acc[upd] // cnt[upd, None]).astype(np.uint8)
        filled[upd] = True
    return out


def _apply_multiband_block_detail(
    consensus_lin: np.ndarray,
    best_lin: np.ndarray,
    active_mask: np.ndarray,
) -> np.ndarray:
    """2-band Laplacian frequency split on a block: smooth consensus low-freq + sharpest best-view detail."""
    if not np.any(active_mask):
        return consensus_lin
    valid_f = active_mask.astype(np.float32)[:, :, None]
    w_blur = np.maximum(cv2.GaussianBlur(valid_f[:, :, 0], (0, 0), 2.0)[:, :, None], 1e-5)
    low_cons = cv2.GaussianBlur(consensus_lin * valid_f, (0, 0), 2.0) / w_blur
    low_best = cv2.GaussianBlur(best_lin * valid_f, (0, 0), 2.0) / w_blur
    high_detail = (best_lin - low_best) * 0.70
    combined = np.where(active_mask[:, :, None], np.clip(low_cons + high_detail, 0.0, 1.0), consensus_lin)
    return combined.astype(np.float32, copy=False)


def export_ktx2_texture(
    png_bytes: bytes,
    out_ktx2_path: Path,
    *,
    preserve_archival_png_path: Path | None = None,
) -> dict:
    """Generate optional KTX2/Basis Universal visualization asset without modifying lossless PNG archival data."""
    out_ktx2_path = Path(out_ktx2_path)
    out_ktx2_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = Path(preserve_archival_png_path) if preserve_archival_png_path else out_ktx2_path.with_suffix(".png")
    if preserve_archival_png_path is not None or not png_path.is_file():
        png_path.write_bytes(png_bytes)

    toktx = shutil.which("toktx")
    basisu = shutil.which("basisu")
    if toktx:
        cmd = [toktx, "--t2", "--encode", "uastc", "--uastc_quality", "2", "--zcmp", "5", str(out_ktx2_path), str(png_path)]
        tool = "toktx"
    elif basisu:
        cmd = [basisu, "-ktx2", "-uastc", "-uastc_level", "2", "-file", str(png_path), "-output_file", str(out_ktx2_path)]
        tool = "basisu"
    else:
        return {
            "ktx2_generated": False,
            "tool": None,
            "archival_png_preserved": True,
            "reason": "toktx/basisu CLI not installed on this host; lossless archival PNG preserved.",
        }

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
        return {
            "ktx2_generated": True,
            "tool": tool,
            "ktx2_path": str(out_ktx2_path),
            "ktx2_bytes": out_ktx2_path.stat().st_size,
            "archival_png_preserved": True,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "ktx2_generated": False,
            "tool": tool,
            "archival_png_preserved": True,
            "reason": f"{tool} execution failed: {exc}",
        }


def evaluate_metal_texturing() -> dict:
    """Inspect host hardware and report exact status of GPU vs CPU UV texture baking."""
    root_dir = Path(__file__).resolve().parents[2]
    metal_dir = root_dir / "apps" / "macos-tsdf" / "Sources" / "ScanMergeMetalTSDF"
    has_metal_sources = metal_dir.is_dir()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "metal_texture_bake_shader_implemented": False,
        "metal_tsdf_sources_present": has_metal_sources,
        "active_backend": "cpu_bounded_float32_blocks",
        "ktx2_tools": {
            "toktx": shutil.which("toktx") is not None,
            "basisu": shutil.which("basisu") is not None,
        },
        "note": (
            "UV texture projection and blending run on bounded float32 CPU blocks using SciPy/OpenCV "
            "with spatially indexed camera candidates; Metal shaders currently accelerate TSDF fusion only."
        ),
    }


def _block_texel_coords(
    tri_block: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_px: np.ndarray,
    face_normals: np.ndarray,
    bx: int,
    by: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ly, lx = np.nonzero(tri_block >= 0)
    if len(ly) == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, empty_i, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    gx = lx + bx
    gy = ly + by
    tids = tri_block[ly, lx]
    A = uv_px[faces[tids, 0]]
    B = uv_px[faces[tids, 1]]
    C = uv_px[faces[tids, 2]]
    P2 = np.column_stack([gx.astype(np.float64) + 0.5, gy.astype(np.float64) + 0.5])
    e0 = B - A
    e1 = C - A
    e2 = P2 - A
    denom = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    valid_tri = np.abs(denom) > 1e-9
    safe_denom = np.where(valid_tri, denom, 1.0)
    w1 = np.where(valid_tri, (e2[:, 0] * e1[:, 1] - e2[:, 1] * e1[:, 0]) / safe_denom, 1.0 / 3.0)
    w2 = np.where(valid_tri, (e0[:, 0] * e2[:, 1] - e0[:, 1] * e2[:, 0]) / safe_denom, 1.0 / 3.0)
    w0 = np.clip(1.0 - w1 - w2, 0.0, 1.0)
    w1 = np.clip(w1, 0.0, 1.0)
    w2 = np.clip(w2, 0.0, 1.0)
    wsum = np.maximum(w0 + w1 + w2, 1e-12)
    w0 /= wsum
    w1 /= wsum
    w2 /= wsum

    pts = (
        w0[:, None] * vertices[faces[tids, 0]]
        + w1[:, None] * vertices[faces[tids, 1]]
        + w2[:, None] * vertices[faces[tids, 2]]
    )
    normals = face_normals[tids]
    return ly.astype(np.int32), lx.astype(np.int32), tids.astype(np.int32), pts, normals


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
    *,
    tag_mask_mode: str | None = None,
    block_size: int = 256,
    white_balance: bool = True,
    multi_band: bool = False,
    checkpoint_dir: Path | None = None,
    cancel_event=None,
    progress=None,
    validated_bounded_baking: bool = False,
    allow_8192: bool = False,
    accumulate_dtype=np.float32,
) -> tuple[bytes, dict]:
    """Bake multi-view exposure- and white-balance-harmonized texture with bounded block memory."""
    eff_mask_mode = normalize_tag_mask_mode(tag_mask_mode, mask_tags=mask_tags)
    sched = schedule_atlas_config(
        atlas_size, block_size,
        validated_bounded_baking=validated_bounded_baking, allow_8192=allow_8192,
    )
    bs = min(int(block_size), int(atlas_size))
    if int(block_size) not in VALID_BLOCK_SIZES:
        raise ValueError(f"Invalid block_size {block_size}; expected {VALID_BLOCK_SIZES}")

    cache_owned = None
    if load_fn is None or visible_fn is None:
        from scanmerge3d.appearance import _load_frame_data
        from scanmerge3d.tiles import visible
        if load_fn is None:
            cache_owned = BoundedFrameCache(
                max_items=sched["cache_max_items"], max_bytes=sched["cache_max_bytes"]
            )
            load_fn = lambda folder, m, w, h, snaps: _load_frame_data(folder, m, w, h, snaps, cache_owned)
        if visible_fn is None:
            visible_fn = visible

    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    tri_areas = 0.5 * np.linalg.norm(fn, axis=1)
    surface_area_m2 = float(np.sum(tri_areas))
    face_normals = fn / np.maximum((2.0 * tri_areas)[:, None], 1e-12)

    tri_map = _rasterize_triangles(uvs, faces, atlas_size)
    surface_mask = tri_map >= 0
    total_surface_texels = int(np.count_nonzero(surface_mask))

    if total_surface_texels == 0:
        img = np.full((atlas_size, atlas_size, 3), 128, dtype=np.uint8)
        ok, enc = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise ValueError("PNG encoding failed")
        return enc.tobytes(), {
            "observed_texels": 0,
            "unobserved_texels": 0,
            "clean_texels": 0,
            "fallback_masked_texels": 0,
            "strict_excluded_texels": 0,
            "missing_coverage_texels": 0,
            "missing_coverage_fraction": 0.0,
            "texels_per_m2": 0.0,
            "tag_mask_mode": eff_mask_mode,
            "block_size": bs,
            "blocks_processed": 0,
            "blocks_resumed": 0,
            "peak_accumulator_bytes": 0,
            "harmonized_frames": 0,
            "cache_stats": cache_owned.stats() if cache_owned else None,
            "selected": np.full(len(vertices), -1, dtype=np.int32),
        }

    uv_px = uvs.astype(np.float64) * float(atlas_size)
    lower = vertices.min(0)
    upper = vertices.max(0)
    cand_indices = index_frames_to_aabbs(frames, [(lower, upper)], tolerance, visible_fn)[0]
    visible_frames = [frames[i] for i in cand_indices]
    frame_lookup = {id(fr): idx for idx, fr in enumerate(frames)}

    # Partition non-empty atlas blocks and compute block 3D AABBs for spatial camera filtering.
    blocks = []
    block_aabbs = []
    for by in range(0, atlas_size, bs):
        by_end = min(atlas_size, by + bs)
        for bx in range(0, atlas_size, bs):
            bx_end = min(atlas_size, bx + bs)
            tri_sub = tri_map[by:by_end, bx:bx_end]
            tids_blk = np.unique(tri_sub[tri_sub >= 0])
            if not len(tids_blk):
                continue
            v_ids = faces[tids_blk].ravel()
            b_pts = vertices[v_ids]
            blocks.append((by, by_end, bx, bx_end))
            block_aabbs.append((b_pts.min(0), b_pts.max(0)))

    # Probe points across mesh for consistent global exposure & white-balance harmonization
    mask_cache: dict[tuple[Path, int, int], np.ndarray | None] = {}
    n_vis = len(visible_frames)
    gains = np.ones(n_vis, dtype=np.float64)
    wb_gains = np.ones((n_vis, 3), dtype=np.float32)
    if (harmonize or white_balance) and n_vis > 1:
        f_centers = (v0 + v1 + v2) / 3.0
        step_f = max(1, len(f_centers) // 6000)
        probe_pts = f_centers[::step_f]
        probe_nrm = face_normals[::step_f]
        gains, wb_gains = _solve_exposure_and_wb(
            probe_pts, probe_nrm, visible_frames, tolerance, load_fn,
            tag_mask_mode=eff_mask_mode, harmonize=harmonize, white_balance=white_balance,
            mask_cache=mask_cache,
        )

    block_cam_candidates = (
        index_frames_to_aabbs(visible_frames, block_aabbs, tolerance, visible_fn)
        if block_aabbs and visible_frames
        else [[] for _ in blocks]
    )

    cfg_fingerprint = hashlib.sha256(
        json.dumps({
            "atlas_size": int(atlas_size),
            "block_size": int(bs),
            "mask_mode": eff_mask_mode,
            "tolerance": float(tolerance),
            "harmonize": bool(harmonize),
            "white_balance": bool(white_balance),
            "multi_band": bool(multi_band),
            "frames": len(visible_frames),
            "triangles": int(len(faces)),
        }, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)
        meta_file = ckpt_root / "checkpoint_meta.json"
        if meta_file.is_file():
            try:
                old_meta = json.loads(meta_file.read_text())
                if old_meta.get("fingerprint") != cfg_fingerprint:
                    for stale in ckpt_root.glob("block_*.npz"):
                        stale.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass
        meta_file.write_text(json.dumps({"fingerprint": cfg_fingerprint, "total_blocks": len(blocks)}))

    atlas_rgb = np.full((atlas_size, atlas_size, 3), 128, dtype=np.uint8)
    covered_mask = np.zeros((atlas_size, atlas_size), dtype=bool)
    missing_coverage_mask = np.zeros((atlas_size, atlas_size), dtype=bool)

    tri_best_score = np.zeros(len(faces), dtype=np.float32)
    tri_best_frame = np.full(len(faces), -1, dtype=np.int32)
    clean_texels = 0
    fallback_masked_texels = 0
    strict_excluded_texels = 0
    missing_coverage_texels = 0
    blocks_processed = 0
    blocks_resumed = 0
    peak_accum_bytes = 0
    acc_dtype = np.float32 if accumulate_dtype is np.float32 else np.float64

    use_mask = eff_mask_mode != "archival"
    permit_masked_fallback = eff_mask_mode == "prefer_clean"
    strict_clean = eff_mask_mode == "strict_clean"

    def _check_cancel(blk_num: int) -> None:
        if cancel_event is not None:
            is_set = cancel_event() if callable(cancel_event) else bool(cancel_event.is_set())
            if is_set:
                raise BakingCancelledError(f"UV baking cancelled before block {blk_num}/{len(blocks)}")

    # Resume any checkpointed blocks first, and group remaining blocks into bounded-texel batches
    # so each candidate frame is decoded once per batch instead of once per block.
    pending_blocks = []
    for blk_i, (by, by_end, bx, bx_end) in enumerate(blocks):
        _check_cancel(blk_i + 1)
        tri_sub = tri_map[by:by_end, bx:bx_end]
        ckpt_file = (ckpt_root / f"block_{by}_{bx}.npz") if ckpt_root is not None else None
        if ckpt_file is not None and ckpt_file.is_file():
            try:
                with np.load(ckpt_file, allow_pickle=False) as zf:
                    if str(zf["fingerprint"]) == cfg_fingerprint:
                        atlas_rgb[by:by_end, bx:bx_end] = zf["rgb"]
                        covered_mask[by:by_end, bx:bx_end] = zf["covered"]
                        missing_coverage_mask[by:by_end, bx:bx_end] = zf["missing"]
                        clean_texels += int(zf["clean_texels"])
                        fallback_masked_texels += int(zf["fallback_masked_texels"])
                        strict_excluded_texels += int(zf["strict_excluded_texels"])
                        missing_coverage_texels += int(zf["missing_coverage_texels"])
                        tids_u = zf["tri_ids"]
                        if len(tids_u):
                            sc_u = zf["tri_scores"]
                            fr_u = zf["tri_frames"]
                            better_t = sc_u > tri_best_score[tids_u]
                            tri_best_score[tids_u[better_t]] = sc_u[better_t]
                            tri_best_frame[tids_u[better_t]] = fr_u[better_t]
                        blocks_resumed += 1
                        if progress is not None:
                            progress(blk_i + 1, len(blocks), f"Resumed UV block {blk_i + 1}/{len(blocks)}")
                        continue
            except (OSError, ValueError, KeyError):
                pass
        pending_blocks.append((blk_i, by, by_end, bx, bx_end, tri_sub, ckpt_file))

    batch_texel_budget = max(bs * bs, 64 * bs * bs) if (len(blocks) > 4 and n_vis > 8) else 1
    batches = []
    cur_batch = []
    cur_texels = 0
    for item in pending_blocks:
        blk_i, by, by_end, bx, bx_end, tri_sub, ckpt_file = item
        ly, lx, blk_tids, texel_pts, texel_normals = _block_texel_coords(
            tri_sub, vertices, faces, uv_px, face_normals, bx, by
        )
        nt = len(texel_pts)
        if cur_batch and (cur_texels + nt > batch_texel_budget or batch_texel_budget == 1):
            batches.append(cur_batch)
            cur_batch = []
            cur_texels = 0
        cur_batch.append((blk_i, by, by_end, bx, bx_end, tri_sub, ckpt_file, ly, lx, blk_tids, texel_pts, texel_normals))
        cur_texels += nt
    if cur_batch:
        batches.append(cur_batch)

    for batch in batches:
        _check_cancel(batch[0][0] + 1)
        offsets = []
        cur_off = 0
        frame_to_blocks: dict[int, list[int]] = {}
        for pos_in_batch, item in enumerate(batch):
            blk_i = item[0]
            nt = len(item[10])
            offsets.append((cur_off, cur_off + nt))
            cur_off += nt
            for vi in block_cam_candidates[blk_i]:
                frame_to_blocks.setdefault(vi, []).append(pos_in_batch)

        total_nt = cur_off
        batch_pts = np.vstack([item[10] for item in batch]) if len(batch) > 1 else batch[0][10]
        batch_nrm = np.vstack([item[11] for item in batch]) if len(batch) > 1 else batch[0][11]
        unmasked_w = np.zeros(total_nt, dtype=acc_dtype)
        unmasked_c = np.zeros((total_nt, 3), dtype=acc_dtype)
        masked_w = np.zeros(total_nt, dtype=acc_dtype)
        masked_c = np.zeros((total_nt, 3), dtype=acc_dtype)
        unmasked_best_frame = np.full(total_nt, -1, dtype=np.int32)
        unmasked_best_score = np.zeros(total_nt, dtype=np.float32)
        masked_best_frame = np.full(total_nt, -1, dtype=np.int32)
        masked_best_score = np.zeros(total_nt, dtype=np.float32)
        best_view_c = np.zeros((total_nt, 3), dtype=np.float32) if multi_band else None

        batch_bytes = (
            unmasked_w.nbytes + unmasked_c.nbytes + masked_w.nbytes + masked_c.nbytes
            + unmasked_best_frame.nbytes + unmasked_best_score.nbytes
            + masked_best_frame.nbytes + masked_best_score.nbytes
            + (best_view_c.nbytes if best_view_c is not None else 0)
        )
        if batch_bytes > peak_accum_bytes:
            peak_accum_bytes = batch_bytes

        for vi in sorted(frame_to_blocks):
            _check_cancel(batch[0][0] + 1)
            fr = visible_frames[vi]
            folder, m, _K, T, P, w, h, snapshots = fr
            d, conf, rgb = load_fn(folder, m, w, h, snapshots)
            sharp = float(m.get("quality", {}).get("sharpness", 12))
            if not np.isfinite(sharp) or sharp < 0:
                raise ValueError("Invalid sharpness")
            tmask = _get_tag_mask(folder, w, h, mask_cache) if use_mask else None
            scale_rgb = (np.float32(gains[vi]) * wb_gains[vi])[None, :]
            orig_fi = frame_lookup[id(fr)]

            b_positions = frame_to_blocks[vi]
            if len(b_positions) == 1:
                base_off, end_off = offsets[b_positions[0]]
                pts_slice = batch_pts[base_off:end_off]
                nrm_slice = batch_nrm[base_off:end_off]
            elif len(b_positions) == len(batch):
                base_off = 0
                pts_slice = batch_pts
                nrm_slice = batch_nrm
            else:
                base_off = offsets[b_positions[0]][0]
                end_off = offsets[b_positions[-1]][1]
                pts_slice = batch_pts[base_off:end_off]
                nrm_slice = batch_nrm[base_off:end_off]

            res = _texel_frame_observations(pts_slice, nrm_slice, P, T, d, conf, rgb, sharp, tolerance, tmask)
            if res is None:
                continue
            ids, col, score, is_masked = res
            if base_off:
                ids = ids + base_off
            col = (col * scale_rgb).astype(np.float32, copy=False)
            weight = np.power(score, 3).astype(acc_dtype, copy=False)

            if strict_clean and np.any(is_masked):
                mids = ids[is_masked]
                masked_w[mids] += weight[is_masked]
            um = ~is_masked

            if np.any(um):
                uids = ids[um]
                us = score[um]
                uw = weight[um]
                unmasked_w[uids] += uw
                unmasked_c[uids] += col[um].astype(acc_dtype, copy=False) * uw[:, None]
                better = us > unmasked_best_score[uids]
                if np.any(better):
                    bids = uids[better]
                    unmasked_best_score[bids] = us[better]
                    unmasked_best_frame[bids] = orig_fi
                    if best_view_c is not None:
                        best_view_c[bids] = col[um][better]

            if permit_masked_fallback and np.any(is_masked):
                mids = ids[is_masked]
                ms = score[is_masked]
                mw = weight[is_masked]
                masked_w[mids] += mw
                masked_c[mids] += col[is_masked].astype(acc_dtype, copy=False) * mw[:, None]
                better = ms > masked_best_score[mids]
                if np.any(better):
                    bids = mids[better]
                    masked_best_score[bids] = ms[better]
                    masked_best_frame[bids] = orig_fi
                    if best_view_c is not None:
                        best_view_c[bids] = col[is_masked][better]

        for pos_in_batch, item in enumerate(batch):
            blk_i, by, by_end, bx, bx_end, tri_sub, ckpt_file, ly, lx, blk_tids, texel_pts, _ = item
            _check_cancel(blk_i + 1)
            s_off, e_off = offsets[pos_in_batch]
            nt = e_off - s_off
            b_uw = unmasked_w[s_off:e_off]
            b_uc = unmasked_c[s_off:e_off]
            b_mw = masked_w[s_off:e_off]
            b_mc = masked_c[s_off:e_off]
            b_ubf = unmasked_best_frame[s_off:e_off]
            b_ubs = unmasked_best_score[s_off:e_off]
            b_mbf = masked_best_frame[s_off:e_off]
            b_mbs = masked_best_score[s_off:e_off]
            b_bvc = best_view_c[s_off:e_off] if best_view_c is not None else None

            has_u = b_uw > 0.0
            has_m = (~has_u) & (b_mw > 0.0) if permit_masked_fallback else np.zeros(nt, dtype=bool)
            strict_excluded = (~has_u) & (b_mw > 0.0) if strict_clean else np.zeros(nt, dtype=bool)
            obs = has_u | has_m
            missing_blk = ~obs

            blk_h, blk_w = tri_sub.shape
            blk_rgb = np.full((blk_h, blk_w, 3), 128, dtype=np.uint8)

            if multi_band and b_bvc is not None and np.any(obs):
                cons_lin_full = np.zeros((blk_h, blk_w, 3), dtype=np.float32)
                best_lin_full = np.zeros((blk_h, blk_w, 3), dtype=np.float32)
                act_full = np.zeros((blk_h, blk_w), dtype=bool)
                if np.any(has_u):
                    cons_lin_full[ly[has_u], lx[has_u]] = (b_uc[has_u] / b_uw[has_u, None]).astype(np.float32)
                if np.any(has_m):
                    cons_lin_full[ly[has_m], lx[has_m]] = (b_mc[has_m] / b_mw[has_m, None]).astype(np.float32)
                best_lin_full[ly[obs], lx[obs]] = b_bvc[obs]
                act_full[ly[obs], lx[obs]] = True
                blended = _apply_multiband_block_detail(cons_lin_full, best_lin_full, act_full)
                blk_rgb[ly[obs], lx[obs]] = srgb_u8(blended[ly[obs], lx[obs]])
            else:
                if np.any(has_u):
                    blk_rgb[ly[has_u], lx[has_u]] = srgb_u8(b_uc[has_u] / b_uw[has_u, None])
                if np.any(has_m):
                    blk_rgb[ly[has_m], lx[has_m]] = srgb_u8(b_mc[has_m] / b_mw[has_m, None])

            blk_cov = np.zeros((blk_h, blk_w), dtype=bool)
            blk_cov[ly[obs], lx[obs]] = True
            blk_miss = np.zeros((blk_h, blk_w), dtype=bool)
            blk_miss[ly[missing_blk], lx[missing_blk]] = True

            atlas_rgb[by:by_end, bx:bx_end] = blk_rgb
            covered_mask[by:by_end, bx:bx_end] = blk_cov
            missing_coverage_mask[by:by_end, bx:bx_end] = blk_miss

            b_clean = int(np.count_nonzero(has_u))
            b_fb = int(np.count_nonzero(has_m))
            b_excl = int(np.count_nonzero(strict_excluded))
            b_miss = int(np.count_nonzero(missing_blk))
            clean_texels += b_clean
            fallback_masked_texels += b_fb
            strict_excluded_texels += b_excl
            missing_coverage_texels += b_miss

            texel_frame = np.where(has_u, b_ubf, np.where(has_m, b_mbf, -1))
            texel_score = np.where(has_u, b_ubs, np.where(has_m, b_mbs, np.float32(0.0)))
            obs_idx = np.flatnonzero(obs)
            blk_tri_map: dict[int, tuple[float, int]] = {}
            if len(obs_idx):
                order = np.argsort(texel_score[obs_idx])
                s_idx = obs_idx[order]
                for s_t, s_sc, s_fr in zip(blk_tids[s_idx], texel_score[s_idx], texel_frame[s_idx]):
                    t_i = int(s_t)
                    sc_v = float(s_sc)
                    if sc_v > float(tri_best_score[t_i]):
                        tri_best_score[t_i] = sc_v
                        tri_best_frame[t_i] = int(s_fr)
                        blk_tri_map[t_i] = (sc_v, int(s_fr))

            if ckpt_file is not None:
                tids_arr = np.array(list(blk_tri_map.keys()), dtype=np.int32)
                tsc_arr = np.array([blk_tri_map[t][0] for t in tids_arr], dtype=np.float32) if len(tids_arr) else np.empty(0, dtype=np.float32)
                tfr_arr = np.array([blk_tri_map[t][1] for t in tids_arr], dtype=np.int32) if len(tids_arr) else np.empty(0, dtype=np.int32)
                tmp_npz = ckpt_root / f".tmp-{uuid4().hex}.npz"
                try:
                    np.savez(
                        tmp_npz,
                        fingerprint=np.array(cfg_fingerprint),
                        rgb=blk_rgb,
                        covered=blk_cov,
                        missing=blk_miss,
                        clean_texels=np.array(b_clean, dtype=np.int64),
                        fallback_masked_texels=np.array(b_fb, dtype=np.int64),
                        strict_excluded_texels=np.array(b_excl, dtype=np.int64),
                        missing_coverage_texels=np.array(b_miss, dtype=np.int64),
                        tri_ids=tids_arr,
                        tri_scores=tsc_arr,
                        tri_frames=tfr_arr,
                    )
                    tmp_npz.replace(ckpt_file)
                finally:
                    tmp_npz.unlink(missing_ok=True)

            blocks_processed += 1
            if progress is not None:
                progress(blk_i + 1, len(blocks), f"Baked UV block {blk_i + 1}/{len(blocks)}")

    atlas_rgb = _dilate_gutter(atlas_rgb, covered_mask, surface_mask, iterations=3)

    ok, enc = cv2.imencode(".png", atlas_rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("PNG encoding failed")

    missing_mask_png = None
    if strict_clean and missing_coverage_texels > 0:
        mask_u8 = np.where(missing_coverage_mask, np.uint8(255), np.uint8(0))
        ok_m, enc_m = cv2.imencode(".png", mask_u8)
        if ok_m:
            missing_mask_png = enc_m.tobytes()

    selected = np.full(len(vertices), -1, dtype=np.int32)
    vert_score = np.zeros(len(vertices), dtype=np.float32)
    valid_f = np.flatnonzero(tri_best_frame >= 0)
    if len(valid_f):
        for corner in range(3):
            vids = faces[valid_f, corner]
            sc = tri_best_score[valid_f]
            fr = tri_best_frame[valid_f]
            vo = np.argsort(sc)
            vids_s, sc_s, fr_s = vids[vo], sc[vo], fr[vo]
            keep = sc_s > vert_score[vids_s]
            vert_score[vids_s[keep]] = sc_s[keep]
            selected[vids_s[keep]] = fr_s[keep]

    observed_texels = clean_texels + fallback_masked_texels
    texels_per_m2 = (float(observed_texels) / surface_area_m2) if surface_area_m2 > 1e-9 else 0.0
    missing_fraction = (float(missing_coverage_texels) / float(total_surface_texels)) if total_surface_texels > 0 else 0.0

    stats = {
        "observed_texels": int(observed_texels),
        "unobserved_texels": int(total_surface_texels - observed_texels),
        "clean_texels": int(clean_texels),
        "fallback_masked_texels": int(fallback_masked_texels),
        "strict_excluded_texels": int(strict_excluded_texels),
        "missing_coverage_texels": int(missing_coverage_texels),
        "missing_coverage_fraction": round(missing_fraction, 6),
        "missing_coverage_mask_png": missing_mask_png,
        "surface_area_m2": round(surface_area_m2, 6),
        "texels_per_m2": round(texels_per_m2, 2),
        "tag_mask_mode": eff_mask_mode,
        "block_size": int(bs),
        "blocks_total": len(blocks),
        "blocks_processed": blocks_processed,
        "blocks_resumed": blocks_resumed,
        "peak_accumulator_bytes": int(peak_accum_bytes),
        "harmonized_frames": len(visible_frames),
        "white_balance_applied": bool(white_balance and n_vis > 1),
        "multi_band_blending": bool(multi_band),
        "cache_stats": cache_owned.stats() if cache_owned else None,
        "selected": selected,
    }
    return enc.tobytes(), stats


def benchmark_uv_baking(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    frames: list,
    *,
    atlas_size: int = 512,
    block_sizes: tuple[int, ...] = (128, 256, 512),
    load_fn=None,
    visible_fn=None,
) -> dict:
    """Measure wall time and peak accumulator footprint across block configurations vs float64 monolithic baseline."""
    t0 = time.perf_counter()
    _, legacy_stats = bake_atlas(
        vertices, faces, uvs, frames,
        atlas_size=atlas_size, block_size=min(512, max(128, atlas_size)),
        white_balance=False, multi_band=False,
        load_fn=load_fn, visible_fn=visible_fn, accumulate_dtype=np.float64,
    )
    legacy_s = time.perf_counter() - t0

    runs = []
    for bs in block_sizes:
        if bs > atlas_size:
            continue
        ts = time.perf_counter()
        _, st = bake_atlas(
            vertices, faces, uvs, frames,
            atlas_size=atlas_size, block_size=bs,
            white_balance=True, multi_band=False,
            load_fn=load_fn, visible_fn=visible_fn, accumulate_dtype=np.float32,
        )
        runs.append({
            "block_size": int(bs),
            "wall_s": round(time.perf_counter() - ts, 4),
            "peak_accumulator_bytes": st["peak_accumulator_bytes"],
            "observed_texels": st["observed_texels"],
            "texels_per_m2": st["texels_per_m2"],
        })

    return {
        "atlas_size": int(atlas_size),
        "float64_monolithic_wall_s": round(legacy_s, 4),
        "float64_peak_accumulator_bytes": legacy_stats["peak_accumulator_bytes"],
        "block_runs": runs,
        "metal_evaluation": evaluate_metal_texturing(),
    }
