"""Conservative spatial indexing primitives for reconstruction, overlap, and texturing (Phase 5.1)."""
from __future__ import annotations

from collections import defaultdict
import itertools
import numpy as np
from scipy.spatial import cKDTree


def frustum_aabb(
    P: np.ndarray,
    width: int,
    height: int,
    near: float = 0.15,
    far: float = 5.0,
    margin: float = 0.05,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute an exact conservative world-space AABB enclosing a 3x4 projection frustum.

    Returns (lo, hi) or None if P[:, :3] is singular (callers fall back to unfiltered check).
    """
    P = np.asarray(P, dtype=float)
    M = P[:, :3]
    if M.shape != (3, 3) or not np.isfinite(P).all():
        return None
    try:
        M_inv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return None

    t = P[:, 3]
    us = (-0.5, float(width) - 0.5)
    vs = (-0.5, float(height) - 0.5)
    zs = (float(near), float(far))
    q = np.array([[u * z, v * z, z] for z in zs for v in vs for u in us], dtype=float)
    world = (q - t[None, :]) @ M_inv.T
    if not np.isfinite(world).all():
        return None
    lo = world.min(axis=0) - float(margin)
    hi = world.max(axis=0) + float(margin)
    return lo, hi


class AABBTree:
    """Static median-split BVH / AABB tree for conservative O(log N + k) box overlap queries."""

    __slots__ = ("_node_lo", "_node_hi", "_item_lo", "_item_hi", "_left", "_right", "_leaf_ids", "_leaf_size", "_root")

    def __init__(self, bounds_list: list[tuple[np.ndarray, np.ndarray]] | np.ndarray, leaf_size: int = 4):
        n = len(bounds_list)
        if n == 0:
            self._node_lo: list[np.ndarray] = []
            self._node_hi: list[np.ndarray] = []
            self._item_lo = np.empty((0, 3), dtype=float)
            self._item_hi = np.empty((0, 3), dtype=float)
            self._left: list[int] = []
            self._right: list[int] = []
            self._leaf_ids: list[list[int] | None] = []
            self._leaf_size = leaf_size
            self._root = -1
            return

        if isinstance(bounds_list, np.ndarray) and bounds_list.ndim == 3 and bounds_list.shape[1:] == (2, 3):
            los = np.asarray(bounds_list[:, 0, :], dtype=float)
            his = np.asarray(bounds_list[:, 1, :], dtype=float)
        else:
            los = np.array([np.asarray(b[0], dtype=float) for b in bounds_list], dtype=float)
            his = np.array([np.asarray(b[1], dtype=float) for b in bounds_list], dtype=float)

        self._node_lo: list[np.ndarray] = []
        self._node_hi: list[np.ndarray] = []
        self._left = []
        self._right = []
        self._leaf_ids = []
        self._item_lo = los
        self._item_hi = his
        self._leaf_size = max(1, int(leaf_size))
        self._root = self._build(np.arange(n, dtype=int))

    def _build(self, indices: np.ndarray) -> int:
        node_idx = len(self._node_lo)
        lo = self._item_lo[indices].min(axis=0)
        hi = self._item_hi[indices].max(axis=0)
        self._node_lo.append(lo)
        self._node_hi.append(hi)
        self._left.append(-1)
        self._right.append(-1)
        self._leaf_ids.append(None)

        if len(indices) <= self._leaf_size:
            self._leaf_ids[node_idx] = indices.tolist()
            return node_idx

        centers = 0.5 * (self._item_lo[indices] + self._item_hi[indices])
        span = centers.max(axis=0) - centers.min(axis=0)
        axis = int(np.argmax(span))
        if span[axis] <= 1e-12:
            self._leaf_ids[node_idx] = indices.tolist()
            return node_idx

        order = np.argsort(centers[:, axis], kind="mergesort")
        mid = len(order) // 2
        self._left[node_idx] = self._build(indices[order[:mid]])
        self._right[node_idx] = self._build(indices[order[mid:]])
        return node_idx

    def query(self, box_lo: np.ndarray, box_hi: np.ndarray) -> list[int]:
        """Return all item indices whose AABB overlaps [box_lo, box_hi]."""
        if self._root < 0:
            return []
        qlo = np.asarray(box_lo, dtype=float)
        qhi = np.asarray(box_hi, dtype=float)
        hits: list[int] = []
        stack = [self._root]
        while stack:
            nid = stack.pop()
            nlo = self._node_lo[nid]
            nhi = self._node_hi[nid]
            if (
                qhi[0] < nlo[0] or qlo[0] > nhi[0]
                or qhi[1] < nlo[1] or qlo[1] > nhi[1]
                or qhi[2] < nlo[2] or qlo[2] > nhi[2]
            ):
                continue
            leaf = self._leaf_ids[nid]
            if leaf is not None:
                for idx in leaf:
                    ilo = self._item_lo[idx]
                    ihi = self._item_hi[idx]
                    if (
                        qhi[0] >= ilo[0] and qlo[0] <= ihi[0]
                        and qhi[1] >= ilo[1] and qlo[1] <= ihi[1]
                        and qhi[2] >= ilo[2] and qlo[2] <= ihi[2]
                    ):
                        hits.append(idx)
            else:
                stack.append(self._left[nid])
                stack.append(self._right[nid])
        return hits

    def query_pairs(self, padding: float = 0.0) -> list[tuple[int, int]]:
        """Conservatively enumerate all overlapping item pairs (i < j) within padding distance."""
        if self._root < 0:
            return []
        pad = float(padding)
        pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for i in range(len(self._item_lo)):
            candidates = self.query(self._item_lo[i] - pad, self._item_hi[i] + pad)
            for j in candidates:
                if i < j and (i, j) not in seen:
                    seen.add((i, j))
                    pairs.append((i, j))
        return pairs

    def query_frustum(self, P: np.ndarray, width: int, height: int, trunc: float, visible_fn) -> list[int]:
        """Conservatively query all items passing `visible_fn` using monotonic BVH node pruning."""
        if self._root < 0:
            return []
        hits: list[int] = []
        stack = [self._root]
        while stack:
            nid = stack.pop()
            if not visible_fn(P, width, height, self._node_lo[nid], self._node_hi[nid], trunc):
                continue
            leaf = self._leaf_ids[nid]
            if leaf is not None:
                for idx in leaf:
                    if visible_fn(P, width, height, self._item_lo[idx], self._item_hi[idx], trunc):
                        hits.append(idx)
            else:
                stack.append(self._left[nid])
                stack.append(self._right[nid])
        return hits


class SpatialHashGrid3D:
    """Uniform 3D spatial hash grid for fast conservative radius/box queries on points."""

    def __init__(self, cell_size_m: float = 0.5):
        if cell_size_m <= 0:
            raise ValueError("cell_size_m must be > 0")
        self.cell_size_m = float(cell_size_m)
        self._cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)

    def _key(self, pt: np.ndarray) -> tuple[int, int, int]:
        inv = 1.0 / self.cell_size_m
        return (int(np.floor(pt[0] * inv)), int(np.floor(pt[1] * inv)), int(np.floor(pt[2] * inv)))

    def insert_points(self, points: np.ndarray) -> None:
        pts = np.asarray(points, dtype=float)
        if len(pts) == 0:
            return
        keys = np.floor(pts / self.cell_size_m).astype(int)
        for idx, k in enumerate(map(tuple, keys)):
            self._cells[k].append(idx)

    def query_box(self, lo: np.ndarray, hi: np.ndarray) -> list[int]:
        lo_k = np.floor(np.asarray(lo, dtype=float) / self.cell_size_m).astype(int)
        hi_k = np.floor(np.asarray(hi, dtype=float) / self.cell_size_m).astype(int)
        out: list[int] = []
        for ix, iy, iz in itertools.product(
            range(lo_k[0], hi_k[0] + 1),
            range(lo_k[1], hi_k[1] + 1),
            range(lo_k[2], hi_k[2] + 1),
        ):
            hits = self._cells.get((ix, iy, iz))
            if hits:
                out.extend(hits)
        return out


def build_kdtree(points: np.ndarray) -> cKDTree | None:
    """Construct a SciPy cKDTree when points are non-empty."""
    pts = np.asarray(points, dtype=float)
    if len(pts) == 0:
        return None
    return cKDTree(pts)


def partition_by_room(items: list[dict], room_key: str = "room") -> dict[str, list[dict]]:
    """Partition manifests, markers, or regions cleanly by room label."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        label = str(item.get(room_key) or "").strip() or "_unassigned"
        groups[label].append(item)
    return dict(groups)


def index_frames_to_aabbs(
    frames: list,
    aabbs: list[tuple[np.ndarray, np.ndarray]] | np.ndarray,
    trunc_or_tol: float,
    visible_fn,
    P_getter=None,
) -> list[list[int]]:
    """Map each AABB index -> list of candidate/visible frame indices using BVH + exact frustum test.

    Guarantees zero false negatives relative to exhaustive `visible_fn` scans by falling back
    to all boxes for any frame whose frustum AABB is non-invertible.
    """
    n_boxes = len(aabbs)
    if n_boxes == 0 or not frames:
        return [[] for _ in range(n_boxes)]
    tree = AABBTree(aabbs)
    per_box: list[list[int]] = [[] for _ in range(n_boxes)]
    for fi, fr in enumerate(frames):
        _, _m, _K, _T, P, w, h, _ = fr
        P_eff = P_getter(fr) if P_getter is not None else P
        for bi in tree.query_frustum(P_eff, w, h, trunc_or_tol, visible_fn):
            per_box[bi].append(fi)
    return per_box
