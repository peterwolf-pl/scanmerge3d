"""Derived 2D floor-plan extraction, straightening, door-stitching, and export.

Combines point-cloud cleanup and dominant-angle wall straightening (inspired by
3d-scanner) with multi-room door alignment and CAD/SVG/PDF/OpenPlan3D interchange
(inspired by openPlan3D). All math is metric float64; raw captures stay untouched.
"""
from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4
import xml.sax.saxutils as xml_escape

import ezdxf
import numpy as np
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as pdf_canvas
from scipy.spatial import cKDTree

from .glb_tiles import write_glb
from .tiles import atomic_json, sha

DEFAULT_WALL_THICKNESS_M = 0.14
DEFAULT_WALL_HEIGHT_M = 2.60
COORDINATE_STATUS = "Derived floor plan prior; not surveyed"


# ---------------------------------------------------------------------------
# Point-cloud cleanup & plane/wall extraction (3d-scanner style)
# ---------------------------------------------------------------------------

def voxel_downsample(points: np.ndarray, voxel_size: float = 0.025) -> np.ndarray:
    """Metric voxel-grid centroid averaging in float64."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("Expected (N, 3) point cloud")
    if voxel_size <= 0 or not math.isfinite(voxel_size):
        raise ValueError("voxel_size must be positive and finite")
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / voxel_size).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(sums, inverse, pts)
    return sums / counts[:, None]


def remove_statistical_outliers(
    points: np.ndarray, k: int = 8, std_ratio: float = 2.0
) -> np.ndarray:
    """Drop isolated points using k-nearest-neighbor mean distance."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("Expected (N, 3) point cloud")
    if len(pts) <= k + 1 or k < 1:
        return pts
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=k + 1)
    mean_d = dists[:, 1:].mean(axis=1)
    mu = float(mean_d.mean())
    sigma = float(mean_d.std())
    if sigma < 1e-9:
        return pts
    return pts[mean_d <= mu + std_ratio * sigma]


def detect_floor_height(points: np.ndarray) -> float:
    """Estimate horizontal ARKit Y-up floor elevation robustly."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return 0.0
    ys = pts[:, 1]
    lo, hi = np.percentile(ys, [2.0, 40.0])
    band = ys[(ys >= lo - 0.02) & (ys <= hi + 0.02)]
    if len(band) < 16:
        return float(np.min(ys))
    hist, edges = np.histogram(band, bins=max(8, int(math.ceil((hi - lo + 0.04) / 0.025))))
    peak_idx = int(np.argmax(hist))
    y0 = 0.5 * (edges[peak_idx] + edges[peak_idx + 1])
    inliers = ys[np.abs(ys - y0) <= 0.04]
    return float(np.median(inliers)) if len(inliers) else float(y0)


def _split_and_fit_wall_runs(
    pts_2d: np.ndarray,
    direction: np.ndarray,
    origin: np.ndarray,
    *,
    min_length: float,
    max_gap: float,
    min_inliers: int,
) -> list[dict[str, Any]]:
    """Split collinear 2D inliers at gaps and return metric wall segments."""
    rel = pts_2d - origin
    along = rel @ direction
    perp = rel[:, 0] * (-direction[1]) + rel[:, 1] * direction[0]
    order = np.argsort(along)
    s_along = along[order]
    s_perp = perp[order]
    gaps = np.where(np.diff(s_along) > max_gap)[0]
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps + 1, [len(s_along)]))
    segments: list[dict[str, Any]] = []
    for a, b in zip(starts, ends):
        if b - a < min_inliers:
            continue
        t0, t1 = float(s_along[a]), float(s_along[b - 1])
        length = t1 - t0
        if length < min_length:
            continue
        # Center perpendicularly on median offset of this segment's points
        p_med = float(np.median(s_perp[a:b]))
        normal = np.array([-direction[1], direction[0]], dtype=np.float64)
        base = origin + p_med * normal
        p0 = base + t0 * direction
        p1 = base + t1 * direction
        spread = float(2.0 * np.percentile(np.abs(s_perp[a:b] - p_med), 85))
        thickness = min(0.40, max(0.08, spread)) if spread > 0.02 else DEFAULT_WALL_THICKNESS_M
        segments.append(
            {
                "start": [float(p0[0]), float(p0[1])],
                "end": [float(p1[0]), float(p1[1])],
                "thickness": round(thickness, 4),
            }
        )
    return segments


def _object_corners(center: list[float], dx: float, dz: float, yaw_rad: float) -> list[list[float]]:
    ux, uz = math.cos(yaw_rad), math.sin(yaw_rad)
    nx, nz = -uz, ux
    hw, hd = 0.5 * float(dx), 0.5 * float(dz)
    cx, cz = float(center[0]), float(center[1])
    return [
        [cx - hw * ux - hd * nx, cz - hw * uz - hd * nz],
        [cx + hw * ux - hd * nx, cz + hw * uz - hd * nz],
        [cx + hw * ux + hd * nx, cz + hw * uz + hd * nz],
        [cx - hw * ux + hd * nx, cz - hw * uz + hd * nz],
    ]


def _classify_furniture_cluster(dx: float, dy: float, dz: float, elevation: float) -> str:
    lo, hi = min(dx, dz), max(dx, dz)
    if dy >= 1.35 and lo <= 0.85:
        return "storage"
    if hi >= 1.4 and 0.6 <= lo <= 1.2 and 0.6 <= dy <= 1.05:
        return "sofa"
    if 0.6 <= dy <= 1.0 and lo >= 0.45 and elevation <= 0.15:
        return "table"
    if dy <= 0.6 and lo <= 0.75:
        return "chair"
    return "object"


def detect_furniture_from_points(
    points: np.ndarray,
    walls: list[dict[str, Any]],
    y_floor: float,
    *,
    min_height: float = 0.20,
    cluster_radius: float = 0.16,
    min_points: int = 14,
    max_objects: int = 40,
) -> list[dict[str, Any]]:
    """Cluster interior non-wall 3D points into oriented 2D/3D furniture bounding boxes."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < min_points:
        return []
    band = pts[(pts[:, 1] >= y_floor + 0.12) & (pts[:, 1] <= y_floor + 2.15)]
    if len(band) < min_points:
        return []

    # Exclude points belonging to detected walls
    if walls:
        keep = np.ones(len(band), dtype=bool)
        for w in walls:
            sx, sz = w["start"]
            ex, ez = w["end"]
            vx, vz = ex - sx, ez - sz
            len2 = vx * vx + vz * vz
            if len2 < 1e-8:
                continue
            t = np.clip(((band[:, 0] - sx) * vx + (band[:, 2] - sz) * vz) / len2, 0.0, 1.0)
            px = sx + t * vx
            pz = sz + t * vz
            dist = np.hypot(band[:, 0] - px, band[:, 2] - pz)
            margin = 0.5 * float(w.get("thickness", DEFAULT_WALL_THICKNESS_M)) + 0.14
            keep &= dist > margin
        band = band[keep]

    if len(band) < min_points:
        return []

    # Downsample to 4 cm voxels for deterministic fast clustering
    pts_ds = voxel_downsample(band, voxel_size=0.04)
    if len(pts_ds) < min_points:
        return []

    xy = np.column_stack((pts_ds[:, 0], pts_ds[:, 2]))
    tree = cKDTree(xy)
    adj = tree.query_ball_tree(tree, r=cluster_radius)
    visited = np.zeros(len(pts_ds), dtype=bool)
    clusters: list[list[int]] = []
    for idx in range(len(pts_ds)):
        if visited[idx]:
            continue
        stack = [idx]
        visited[idx] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        if len(comp) >= min_points:
            clusters.append(comp)

    clusters.sort(key=len, reverse=True)
    objects: list[dict[str, Any]] = []
    for comp in clusters[:max_objects]:
        c_pts = pts_ds[comp]
        c_xy = xy[comp]
        y_lo = float(np.percentile(c_pts[:, 1], 2.0))
        y_hi = float(np.percentile(c_pts[:, 1], 98.0))
        dy = y_hi - y_lo
        if dy < min_height:
            continue
        mean_xy = c_xy.mean(axis=0)
        _, _, vt = np.linalg.svd(c_xy - mean_xy, full_matrices=False)
        ux, uz = float(vt[0, 0]), float(vt[0, 1])
        yaw = math.atan2(uz, ux)
        nx, nz = -uz, ux
        rel = c_xy - mean_xy
        proj_u = rel @ np.array([ux, uz])
        proj_n = rel @ np.array([nx, nz])
        u0, u1 = float(np.percentile(proj_u, 2.0)), float(np.percentile(proj_u, 98.0))
        n0, n1 = float(np.percentile(proj_n, 2.0)), float(np.percentile(proj_n, 98.0))
        dx, dz = max(0.05, u1 - u0), max(0.05, n1 - n0)
        if max(dx, dz) < 0.25 or min(dx, dz) < 0.14 or max(dx, dz) > 5.5:
            continue
        center_xy = mean_xy + 0.5 * (u0 + u1) * np.array([ux, uz]) + 0.5 * (n0 + n1) * np.array([nx, nz])
        center = [float(center_xy[0]), float(center_xy[1])]
        elev = max(0.0, y_lo - y_floor)
        objects.append(
            {
                "id": f"obj_{len(objects) + 1:03d}",
                "category": _classify_furniture_cluster(dx, dy, dz, elev),
                "center": center,
                "corners": _object_corners(center, dx, dz, yaw),
                "size": [round(dx, 4), round(dy, 4), round(dz, 4)],
                "yaw_rad": yaw,
                "elevation_m": round(elev, 4),
                "story": 0,
                "detected_from": "pointcloud",
            }
        )
    return objects


def extract_walls_from_points(
    points: np.ndarray,
    *,
    voxel_size: float = 0.025,
    outlier_k: int = 8,
    slice_low: float = 0.35,
    slice_high: float = 2.05,
    line_dist_tol: float = 0.045,
    min_wall_length: float = 0.35,
    max_gap: float = 0.22,
    min_inliers: int = 20,
    max_walls: int = 48,
    detect_objects: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract a metric 2D wall floor plan (and optional interior furniture) from an ARKit Y-up 3D point cloud."""
    pts = voxel_downsample(points, voxel_size=voxel_size)
    if outlier_k >= 2 and len(pts) > outlier_k + 4:
        pts = remove_statistical_outliers(pts, k=outlier_k, std_ratio=2.0)
    if len(pts) < min_inliers:
        return empty_plan(source="pointcloud")

    y_floor = detect_floor_height(pts)
    ceiling_est = float(np.percentile(pts[:, 1], 98.0)) - y_floor
    wall_height = min(4.5, max(1.8, ceiling_est)) if math.isfinite(ceiling_est) else DEFAULT_WALL_HEIGHT_M

    # Prefer the upper wall band above typical furniture height before falling back to lower bands.
    wall_pts = np.empty((0, 3), dtype=np.float64)
    for lo_off, hi_off, min_need in [
        (1.55, 2.35, max(min_inliers * 4, 80)),
        (1.05, 2.25, max(min_inliers * 2, 40)),
        (slice_low, slice_high, min_inliers),
        (0.15, 4.0, min_inliers),
    ]:
        cand = pts[(pts[:, 1] >= y_floor + lo_off) & (pts[:, 1] <= y_floor + hi_off)]
        if len(cand) >= min_need:
            wall_pts = cand
            break
    if len(wall_pts) < min_inliers:
        return empty_plan(source="pointcloud")

    # ARKit XZ -> 2D plan XY (matching RoomPlan convention)
    xy = np.column_stack((wall_pts[:, 0], wall_pts[:, 2])).astype(np.float64)
    # 2D density collapse onto 2 cm grid so dense patches do not bias RANSAC
    xy_keys = np.floor(xy / max(0.015, voxel_size)).astype(np.int64)
    _, uniq_idx = np.unique(xy_keys, axis=0, return_index=True)
    rem = xy[uniq_idx]

    rng = np.random.default_rng(seed)
    walls: list[dict[str, Any]] = []
    while len(rem) >= min_inliers and len(walls) < max_walls:
        n = len(rem)
        iters = min(320, max(90, n // 2))
        best_inliers: np.ndarray | None = None
        best_count = 0
        for _ in range(iters):
            i, j = rng.integers(0, n, size=2)
            if i == j:
                continue
            d = rem[j] - rem[i]
            norm = float(np.hypot(d[0], d[1]))
            if norm < 0.15:
                continue
            u = d / norm
            # Distance from each point to line through rem[i] with direction u
            rel = rem - rem[i]
            perp = np.abs(rel[:, 0] * (-u[1]) + rel[:, 1] * u[0])
            inliers = perp <= line_dist_tol
            cnt = int(np.count_nonzero(inliers))
            if cnt > best_count:
                best_count = cnt
                best_inliers = inliers
        if best_inliers is None or best_count < min_inliers:
            break

        inlier_pts = rem[best_inliers]
        origin = inlier_pts.mean(axis=0)
        centered = inlier_pts - origin
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        direction = vt[0] / np.linalg.norm(vt[0])
        # Refine inlier mask with PCA line
        rel_all = rem - origin
        refined_mask = np.abs(rel_all[:, 0] * (-direction[1]) + rel_all[:, 1] * direction[0]) <= line_dist_tol
        if int(np.count_nonzero(refined_mask)) < min_inliers:
            break
        runs = _split_and_fit_wall_runs(
            rem[refined_mask],
            direction,
            origin,
            min_length=min_wall_length,
            max_gap=max_gap,
            min_inliers=min_inliers,
        )
        for seg in runs:
            walls.append(
                {
                    "id": f"wall_{len(walls) + 1:03d}",
                    "start": seg["start"],
                    "end": seg["end"],
                    "thickness": seg["thickness"],
                    "height": round(wall_height, 3),
                    "story": 0,
                }
            )
            if len(walls) >= max_walls:
                break
        rem = rem[~refined_mask]
        if not runs:
            # Avoid looping forever on dense non-wall clusters
            continue

    plan = empty_plan(source="pointcloud")
    plan["walls"] = walls
    if detect_objects:
        plan["objects"] = detect_furniture_from_points(pts, walls, y_floor)
    plan["metadata"]["floor_y_m"] = round(y_floor, 4)
    plan["metadata"]["points_input"] = int(len(points))
    plan["metadata"]["points_cleaned"] = int(len(pts))
    return finalize_metrics(plan)


def extract_plan_from_capture(capture_dir: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Sample a .scanmerge session safely and extract a 2D wall floor plan."""
    from .geometry_merge import sample_session

    points = sample_session(Path(capture_dir))
    plan = extract_walls_from_points(points, **kwargs)
    plan["metadata"]["capture"] = Path(capture_dir).name
    return plan


# ---------------------------------------------------------------------------
# RoomPlan JSON parsing (openPlan3D + 3d-scanner compatible)
# ---------------------------------------------------------------------------

def empty_plan(source: str = "roomplan") -> dict[str, Any]:
    return {
        "schema_version": 1,
        "units": "m",
        "walls": [],
        "doors": [],
        "windows": [],
        "openings": [],
        "floors": [],
        "sections": [],
        "objects": [],
        "stories": [{"index": 0, "name": "Ground"}],
        "wall_pieces": [],
        "bounds": [0.0, 0.0, 0.0, 0.0],
        "metrics": {
            "wall_count": 0,
            "door_count": 0,
            "window_count": 0,
            "opening_count": 0,
            "object_count": 0,
            "total_wall_length_m": 0.0,
            "floor_area_m2": 0.0,
            "dominant_angle_deg": 0.0,
        },
        "metadata": {
            "source": source,
            "coordinate_status": COORDINATE_STATUS,
            "straightened": False,
        },
    }


def _category_key(cat: Any) -> str:
    if isinstance(cat, str):
        return cat
    if isinstance(cat, dict) and cat:
        return str(next(iter(cat.keys())))
    return "unknown"


def _surface_endpoints(transform: list[float], length: float) -> tuple[list[float], list[float]]:
    if len(transform) < 16:
        raise ValueError("RoomPlan transform must have 16 floats")
    cx, cz = float(transform[12]), float(transform[14])
    ax, az = float(transform[0]), float(transform[2])
    n = math.hypot(ax, az)
    if n < 1e-9:
        ux, uz = 1.0, 0.0
    else:
        ux, uz = ax / n, az / n
    half = 0.5 * float(length)
    return [cx - half * ux, cz - half * uz], [cx + half * ux, cz + half * uz]


def _project_fraction(wall: dict[str, Any], cx: float, cz: float) -> float:
    sx, sy = wall["start"]
    ex, ey = wall["end"]
    dx, dy = ex - sx, ey - sy
    len2 = dx * dx + dy * dy
    if len2 < 1e-12:
        return 0.5
    t = ((cx - sx) * dx + (cz - sy) * dy) / len2
    return float(min(1.0, max(0.0, t)))


def parse_roomplan(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse Apple CapturedRoom / CapturedStructure or openPlan3D handoff JSON."""
    if not isinstance(payload, dict):
        raise ValueError("RoomPlan payload must be a JSON object")
    plan = empty_plan(source="roomplan")
    raw_stories = payload.get("stories")
    if isinstance(raw_stories, list) and raw_stories:
        plan["stories"] = [
            {"index": int(s.get("index", 0)), "name": str(s.get("name", f"Level {s.get('index', 0)}"))}
            for s in raw_stories
            if isinstance(s, dict)
        ]

    walls_by_id: dict[str, dict[str, Any]] = {}
    for idx, w in enumerate(payload.get("walls") or []):
        dims = w.get("dimensions") or [0.0, DEFAULT_WALL_HEIGHT_M, DEFAULT_WALL_THICKNESS_M]
        length = float(dims[0]) if len(dims) > 0 else 0.0
        if length < 0.02:
            continue
        height = float(dims[1]) if len(dims) > 1 and dims[1] > 0.05 else DEFAULT_WALL_HEIGHT_M
        thickness = float(dims[2]) if len(dims) > 2 and dims[2] > 0.01 else DEFAULT_WALL_THICKNESS_M
        start, end = _surface_endpoints(w["transform"], length)
        wid = str(w.get("identifier") or f"wall_{idx + 1:03d}")
        wall = {
            "id": wid,
            "start": start,
            "end": end,
            "thickness": round(thickness, 4),
            "height": round(height, 4),
            "story": int(w.get("story", 0)),
        }
        plan["walls"].append(wall)
        walls_by_id[wid] = wall

    def _find_parent_wall(item: dict[str, Any], cx: float, cz: float, story: int) -> dict[str, Any] | None:
        pid = item.get("parentIdentifier")
        if pid is not None and str(pid) in walls_by_id:
            return walls_by_id[str(pid)]
        best, best_d = None, 0.35
        for wall in plan["walls"]:
            if wall["story"] != story:
                continue
            d = _point_to_segment_distance(cx, cz, wall["start"][0], wall["start"][1], wall["end"][0], wall["end"][1])
            if d < best_d:
                best_d = d
                best = wall
        return best

    for kind_key, target_key in [("doors", "doors"), ("windows", "windows"), ("openings", "openings")]:
        for idx, item in enumerate(payload.get(kind_key) or []):
            t = item.get("transform") or []
            if len(t) < 16:
                continue
            dims = item.get("dimensions") or [0.8, 2.0, 0.1]
            width = float(dims[0]) if len(dims) > 0 else 0.8
            if width < 0.05:
                continue
            height = float(dims[1]) if len(dims) > 1 else 2.0
            story = int(item.get("story", 0))
            cx, cz = float(t[12]), float(t[14])
            parent = _find_parent_wall(item, cx, cz, story)
            if parent is None:
                continue
            entry: dict[str, Any] = {
                "id": str(item.get("identifier") or f"{target_key[:-1]}_{idx + 1:03d}"),
                "wall_id": parent["id"],
                "position": round(_project_fraction(parent, cx, cz), 6),
                "width": round(width, 4),
                "height": round(height, 4),
                "story": story,
            }
            if target_key == "doors":
                cat = item.get("category")
                is_open = False
                if isinstance(cat, dict) and isinstance(cat.get("door"), dict):
                    is_open = bool(cat["door"].get("isOpen", False))
                entry["is_open"] = bool(item.get("isOpen", is_open))
                entry["hinge_left"] = bool(item.get("hingeLeft", True))
                entry["opens_inward"] = bool(item.get("opensInward", True))
                entry["style"] = str(item.get("style", "single"))
            elif target_key == "windows":
                entry["style"] = str(item.get("style", "fixed"))
                if item.get("sillHeight") is not None:
                    entry["sill_height"] = float(item["sillHeight"])
            plan[target_key].append(entry)

    for idx, fl in enumerate(payload.get("floors") or []):
        t = fl.get("transform") or []
        if len(t) < 16:
            continue
        poly_local = fl.get("polygonCorners")
        story = int(fl.get("story", 0))
        m = np.asarray(t, dtype=np.float64).reshape((4, 4), order="F")
        if isinstance(poly_local, list) and len(poly_local) >= 3:
            pts = []
            for p in poly_local:
                v = m @ np.array([float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0, 1.0])
                pts.append([float(v[0]), float(v[2])])
        else:
            dims = fl.get("dimensions") or [0.0, 0.0, 0.0]
            hw, hh = 0.5 * float(dims[0]), 0.5 * float(dims[1])
            if hw < 0.05 or hh < 0.05:
                continue
            pts = []
            for lx, ly in [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]:
                v = m @ np.array([lx, ly, 0.0, 1.0])
                pts.append([float(v[0]), float(v[2])])
        plan["floors"].append({"id": str(fl.get("identifier") or f"floor_{idx + 1:03d}"), "polygon": pts, "story": story})

    for sec in payload.get("sections") or []:
        c = sec.get("center") or []
        if len(c) >= 3:
            plan["sections"].append(
                {
                    "label": str(sec.get("displayName") or sec.get("label") or "Room"),
                    "center": [float(c[0]), float(c[2])],
                    "story": int(sec.get("story", 0)),
                }
            )

    floor_ys = [float(fl["transform"][13]) for fl in (payload.get("floors") or []) if len(fl.get("transform") or []) >= 16]
    if not floor_ys:
        floor_ys = [
            float(w["transform"][13]) - 0.5 * float((w.get("dimensions") or [0.0, DEFAULT_WALL_HEIGHT_M])[1])
            for w in (payload.get("walls") or [])
            if len(w.get("transform") or []) >= 16
        ]
    floor_y = float(np.median(floor_ys)) if floor_ys else 0.0
    if floor_ys:
        plan["metadata"]["floor_y_m"] = round(floor_y, 4)

    for idx, obj in enumerate(payload.get("objects") or []):
        t = obj.get("transform") or []
        dims = obj.get("dimensions") or []
        if len(t) < 16 or len(dims) < 3:
            continue
        m = np.asarray(t, dtype=np.float64).reshape((4, 4), order="F")
        hw, hd = 0.5 * float(dims[0]), 0.5 * float(dims[2])
        corners = []
        for lx, lz in [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]:
            v = m @ np.array([lx, 0.0, lz, 1.0])
            corners.append([float(v[0]), float(v[2])])
        elev = max(0.0, float(t[13]) - 0.5 * float(dims[1]) - floor_y)
        plan["objects"].append(
            {
                "id": str(obj.get("identifier") or f"obj_{idx + 1:03d}"),
                "category": _category_key(obj.get("category")),
                "center": [float(t[12]), float(t[14])],
                "corners": corners,
                "size": [float(dims[0]), float(dims[1]), float(dims[2])],
                "yaw_rad": math.atan2(float(t[2]), float(t[0])),
                "elevation_m": round(elev, 4),
                "story": int(obj.get("story", 0)),
            }
        )

    return finalize_metrics(plan)


# ---------------------------------------------------------------------------
# Straightening & geometric cleanup ("prostowanie skanu")
# ---------------------------------------------------------------------------

def _point_to_segment_distance(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    len2 = dx * dx + dy * dy
    if len2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = min(1.0, max(0.0, ((px - x1) * dx + (py - y1) * dy) / len2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _wall_length(w: dict[str, Any]) -> float:
    return math.hypot(w["end"][0] - w["start"][0], w["end"][1] - w["start"][1])


def _wall_angle(w: dict[str, Any]) -> float:
    return math.atan2(w["end"][1] - w["start"][1], w["end"][0] - w["start"][0])


def dominant_angle(walls: list[dict[str, Any]]) -> float:
    """Length-weighted dominant wall direction modulo 90 degrees (radians)."""
    sx, sy = 0.0, 0.0
    for w in walls:
        length = _wall_length(w)
        if length <= 1e-6:
            continue
        ang = _wall_angle(w)
        sx += length * math.cos(4.0 * ang)
        sy += length * math.sin(4.0 * ang)
    if sx == 0.0 and sy == 0.0:
        return 0.0
    return 0.25 * math.atan2(sy, sx)


def _rotate_xy(pt: list[float], cos_a: float, sin_a: float, pivot: tuple[float, float] = (0.0, 0.0)) -> list[float]:
    dx, dy = pt[0] - pivot[0], pt[1] - pivot[1]
    return [pivot[0] + dx * cos_a - dy * sin_a, pivot[1] + dx * sin_a + dy * cos_a]


def _transform_plan_se2(plan: dict[str, Any], angle_rad: float, tx: float = 0.0, ty: float = 0.0, pivot: tuple[float, float] = (0.0, 0.0)) -> dict[str, Any]:
    out = json.loads(json.dumps(plan))
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)

    def xform(pt: list[float]) -> list[float]:
        r = _rotate_xy(pt, ca, sa, pivot)
        return [r[0] + tx, r[1] + ty]

    for w in out["walls"]:
        w["start"] = xform(w["start"])
        w["end"] = xform(w["end"])
    for fl in out.get("floors", []):
        fl["polygon"] = [xform(p) for p in fl["polygon"]]
    for sec in out.get("sections", []):
        sec["center"] = xform(sec["center"])
    for obj in out.get("objects", []):
        obj["center"] = xform(obj["center"])
        obj["corners"] = [xform(p) for p in obj["corners"]]
        obj["yaw_rad"] = float(obj.get("yaw_rad", 0.0)) + angle_rad
    return out


def _hosted_world_center(wall: dict[str, Any], position: float) -> tuple[float, float]:
    sx, sy = wall["start"]
    ex, ey = wall["end"]
    return sx + (ex - sx) * position, sy + (ey - sy) * position


def _merge_collinear_walls(
    plan: dict[str, Any], *, offset_tol_m: float = 0.06, gap_tol_m: float = 0.14, angle_tol_deg: float = 3.0
) -> None:
    walls = plan["walls"]
    if len(walls) < 2:
        return
    ang_tol = math.radians(angle_tol_deg)

    # Record world centers of hosted openings before merging wall IDs
    opening_anchors: list[tuple[str, dict[str, Any], float, float]] = []
    walls_map = {w["id"]: w for w in walls}
    for kind in ("doors", "windows", "openings"):
        for op in plan.get(kind, []):
            pw = walls_map.get(op["wall_id"])
            if pw is not None:
                wx, wy = _hosted_world_center(pw, op["position"])
                opening_anchors.append((kind, op, wx, wy))

    merged: list[dict[str, Any]] = []
    remap: dict[str, str] = {}
    used = [False] * len(walls)

    for i, base in enumerate(walls):
        if used[i]:
            continue
        used[i] = True
        group = [base]
        base_len = _wall_length(base)
        if base_len < 1e-6:
            continue
        ux = (base["end"][0] - base["start"][0]) / base_len
        uy = (base["end"][1] - base["start"][1]) / base_len
        ox, oy = base["start"]

        changed = True
        while changed:
            changed = False
            # Compute current t-span of group along (ux, uy)
            ts = []
            for gw in group:
                for p in (gw["start"], gw["end"]):
                    ts.append((p[0] - ox) * ux + (p[1] - oy) * uy)
            g_min, g_max = min(ts), max(ts)

            for j, cand in enumerate(walls):
                if used[j] or cand["story"] != base["story"]:
                    continue
                clen = _wall_length(cand)
                if clen < 1e-6:
                    continue
                cx = (cand["end"][0] - cand["start"][0]) / clen
                cy = (cand["end"][1] - cand["start"][1]) / clen
                dot = abs(ux * cx + uy * cy)
                if math.acos(min(1.0, dot)) > ang_tol:
                    continue
                # Perpendicular distances of cand endpoints to base infinite line
                d0 = abs(-(cand["start"][0] - ox) * uy + (cand["start"][1] - oy) * ux)
                d1 = abs(-(cand["end"][0] - ox) * uy + (cand["end"][1] - oy) * ux)
                if max(d0, d1) > offset_tol_m:
                    continue
                ct0 = (cand["start"][0] - ox) * ux + (cand["start"][1] - oy) * uy
                ct1 = (cand["end"][0] - ox) * ux + (cand["end"][1] - oy) * uy
                c_min, c_max = min(ct0, ct1), max(ct0, ct1)
                if c_min <= g_max + gap_tol_m and c_max >= g_min - gap_tol_m:
                    used[j] = True
                    group.append(cand)
                    changed = True

        if len(group) == 1:
            merged.append(base)
            remap[base["id"]] = base["id"]
        else:
            ts, ps = [], []
            for gw in group:
                for p in (gw["start"], gw["end"]):
                    ts.append((p[0] - ox) * ux + (p[1] - oy) * uy)
                    ps.append(-(p[0] - ox) * uy + (p[1] - oy) * ux)
            t_lo, t_hi = min(ts), max(ts)
            p_avg = sum(ps) / len(ps)
            nx, ny = -uy, ux
            new_wall = {
                "id": base["id"],
                "start": [ox + p_avg * nx + t_lo * ux, oy + p_avg * ny + t_lo * uy],
                "end": [ox + p_avg * nx + t_hi * ux, oy + p_avg * ny + t_hi * uy],
                "thickness": round(sum(gw["thickness"] for gw in group) / len(group), 4),
                "height": round(max(gw["height"] for gw in group), 4),
                "story": base["story"],
            }
            merged.append(new_wall)
            for gw in group:
                remap[gw["id"]] = new_wall["id"]

    plan["walls"] = merged
    new_map = {w["id"]: w for w in merged}
    for _, op, wx, wy in opening_anchors:
        new_id = remap.get(op["wall_id"], op["wall_id"])
        op["wall_id"] = new_id
        if new_id in new_map:
            op["position"] = round(_project_fraction(new_map[new_id], wx, wy), 6)


def _snap_endpoints(walls: list[dict[str, Any]], tolerance_m: float = 0.08) -> None:
    """Close corners cleanly while keeping orthogonal walls strictly axis-aligned."""
    if tolerance_m <= 0 or len(walls) < 2:
        return

    def is_h(w: dict[str, Any]) -> bool:
        return abs(w["end"][1] - w["start"][1]) <= 1e-5

    def is_v(w: dict[str, Any]) -> bool:
        return abs(w["end"][0] - w["start"][0]) <= 1e-5

    endpoints: list[tuple[int, str]] = []
    for idx in range(len(walls)):
        endpoints.append((idx, "start"))
        endpoints.append((idx, "end"))

    visited = [False] * len(endpoints)
    for i, (wi, key_i) in enumerate(endpoints):
        if visited[i]:
            continue
        p_i = walls[wi][key_i]
        cluster = [(i, wi, key_i)]
        visited[i] = True
        for j in range(i + 1, len(endpoints)):
            if visited[j]:
                continue
            wj, key_j = endpoints[j]
            if walls[wj]["story"] != walls[wi]["story"]:
                continue
            p_j = walls[wj][key_j]
            if math.hypot(p_i[0] - p_j[0], p_i[1] - p_j[1]) <= tolerance_m:
                visited[j] = True
                cluster.append((j, wj, key_j))

        if len(cluster) < 2:
            continue
        # If cluster mixes purely horizontal and purely vertical walls, intersect lines cleanly
        hs = [walls[widx] for _, widx, _ in cluster if is_h(walls[widx])]
        vs = [walls[widx] for _, widx, _ in cluster if is_v(walls[widx])]
        if hs and vs and len(hs) + len(vs) == len(cluster):
            avg_y = sum(w["start"][1] for w in hs) / len(hs)
            avg_x = sum(w["start"][0] for w in vs) / len(vs)
            target = [avg_x, avg_y]
        else:
            xs = [walls[widx][k][0] for _, widx, k in cluster]
            ys = [walls[widx][k][1] for _, widx, k in cluster]
            target = [sum(xs) / len(xs), sum(ys) / len(ys)]
        for _, widx, k in cluster:
            # Skip snapping both ends of the same tiny wall onto one point
            other = "end" if k == "start" else "start"
            if math.hypot(target[0] - walls[widx][other][0], target[1] - walls[widx][other][1]) > 0.05:
                walls[widx][k] = [target[0], target[1]]


def _ry_se3(theta_rad: float) -> np.ndarray:
    """Rigid 4x4 ARKit Y-up transform matching 2D plan rotation (x, z) by theta_rad."""
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array(
        [
            [c, 0.0, -s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def straighten_furniture(
    plan: dict[str, Any],
    *,
    object_snap_deg: float = 15.0,
    wall_snap_m: float = 0.10,
) -> dict[str, Any]:
    """Align furniture yaw to nearby walls/orthogonal axes and snap flush against close walls."""
    out = json.loads(json.dumps(plan))
    walls = out.get("walls") or []
    objects = out.get("objects") or []
    if not objects:
        out["metadata"]["straightened_objects"] = 0
        return finalize_metrics(out)

    # Candidate wall orientations modulo 90 deg (plus 0 / 90 axis defaults)
    ref_angles = [0.0, 0.5 * math.pi]
    for w in walls:
        if _wall_length(w) >= 0.25:
            ref_angles.append(_wall_angle(w))

    ang_tol = math.radians(max(0.0, object_snap_deg))
    aligned_count = 0
    wall_snapped_count = 0

    for obj in objects:
        dx, _, dz = [float(v) for v in obj["size"]]
        yaw = float(obj.get("yaw_rad", 0.0))
        if ang_tol > 0:
            best_delta = None
            for r_ang in ref_angles:
                for k in range(4):
                    target = r_ang + k * 0.5 * math.pi
                    delta = _wrap_angle(target - yaw)
                    if best_delta is None or abs(delta) < abs(best_delta):
                        best_delta = delta
            if best_delta is not None and abs(best_delta) <= ang_tol:
                yaw = _wrap_angle(yaw + best_delta)
                obj["yaw_rad"] = yaw
                aligned_count += 1

        # Optional wall-flush snap along the object face closest and parallel to a wall
        if wall_snap_m > 0 and walls:
            story = int(obj.get("story", 0))
            cx, cz = float(obj["center"][0]), float(obj["center"][1])
            ux, uz = math.cos(yaw), math.sin(yaw)
            nx, nz = -uz, ux
            best_shift: tuple[float, float] | None = None
            best_err = math.inf
            for w in walls:
                if int(w.get("story", 0)) != story or _wall_length(w) < 0.25:
                    continue
                wlen = _wall_length(w)
                wx = (w["end"][0] - w["start"][0]) / wlen
                wz = (w["end"][1] - w["start"][1]) / wlen
                # Check if object's center projects onto this wall segment (with small margin)
                t_along = ((cx - w["start"][0]) * wx + (cz - w["start"][1]) * wz)
                if t_along < -0.15 or t_along > wlen + 0.15:
                    continue
                wnx, wnz = -wz, wx
                # Compare wall normal against both object local axes (ux, uz) and (nx, nz)
                dot_u = abs(wnx * ux + wnz * uz)
                dot_n = abs(wnx * nx + wnz * nz)
                if max(dot_u, dot_n) < math.cos(math.radians(5.0)):
                    continue
                obj_half_depth = 0.5 * (dx if dot_u >= dot_n else dz)
                signed_dist = (cx - w["start"][0]) * wnx + (cz - w["start"][1]) * wnz
                side = 1.0 if signed_dist >= 0.0 else -1.0
                wall_half_t = 0.5 * float(w.get("thickness", DEFAULT_WALL_THICKNESS_M))
                gap = abs(signed_dist) - wall_half_t - obj_half_depth
                # Nudge if slightly separated (< wall_snap_m) or slightly overlapping wall (< wall_half_t + 0.08)
                if -min(0.12, wall_half_t + 0.06) <= gap <= wall_snap_m and abs(gap) < best_err:
                    best_err = abs(gap)
                    shift_dist = (wall_half_t + obj_half_depth) * side - signed_dist
                    best_shift = (shift_dist * wnx, shift_dist * wnz)
            if best_shift is not None and math.hypot(best_shift[0], best_shift[1]) > 1e-4:
                obj["center"] = [cx + best_shift[0], cz + best_shift[1]]
                wall_snapped_count += 1

        obj["corners"] = _object_corners(obj["center"], dx, dz, obj["yaw_rad"])

    out["metadata"]["straightened_objects"] = aligned_count
    out["metadata"]["wall_snapped_objects"] = wall_snapped_count
    return finalize_metrics(out)


def straighten_plan(
    plan: dict[str, Any],
    *,
    align_dominant: bool = True,
    ortho_snap_deg: float = 8.0,
    endpoint_snap_m: float = 0.08,
    merge_collinear: bool = True,
    collinear_offset_m: float = 0.06,
    collinear_gap_m: float = 0.14,
    straighten_objects: bool = True,
    object_snap_deg: float = 15.0,
    object_wall_snap_m: float = 0.10,
) -> dict[str, Any]:
    """Rotate to dominant axis, snap near-orthogonal walls, merge runs, close corners, and align furniture."""
    dom = dominant_angle(plan.get("walls") or []) if align_dominant else 0.0
    out = _transform_plan_se2(plan, -dom) if abs(dom) > 1e-6 else json.loads(json.dumps(plan))
    prev_t = out["metadata"].get("T_scene_reference")
    prev_mat = np.asarray(prev_t, dtype=np.float64) if prev_t is not None else np.eye(4, dtype=np.float64)
    out["metadata"]["T_scene_reference"] = (_ry_se3(-dom) @ prev_mat).tolist()

    snapped_count = 0
    if ortho_snap_deg > 0:
        tol = math.radians(ortho_snap_deg)
        for w in out["walls"]:
            length = _wall_length(w)
            if length < 1e-6:
                continue
            ang = _wall_angle(w)
            nearest = round(ang / (math.pi / 2.0)) * (math.pi / 2.0)
            if abs(ang - nearest) <= tol:
                mx = 0.5 * (w["start"][0] + w["end"][0])
                my = 0.5 * (w["start"][1] + w["end"][1])
                half = 0.5 * length
                ux, uy = round(math.cos(nearest)), round(math.sin(nearest))
                w["start"] = [mx - half * ux, my - half * uy]
                w["end"] = [mx + half * ux, my + half * uy]
                snapped_count += 1

    if merge_collinear:
        _merge_collinear_walls(
            out,
            offset_tol_m=collinear_offset_m,
            gap_tol_m=collinear_gap_m,
            angle_tol_deg=max(2.0, min(5.0, ortho_snap_deg if ortho_snap_deg > 0 else 3.0)),
        )
    if endpoint_snap_m > 0:
        _snap_endpoints(out["walls"], tolerance_m=endpoint_snap_m)

    out["metadata"]["straightened"] = True
    out["metadata"]["dominant_angle_deg"] = round(math.degrees(dom), 3)
    out["metadata"]["ortho_snapped_walls"] = snapped_count
    if straighten_objects:
        return straighten_furniture(out, object_snap_deg=object_snap_deg, wall_snap_m=object_wall_snap_m)
    return finalize_metrics(out)


def compute_wall_pieces(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Split walls around doors, windows, and openings for clean vector exports."""
    openings_by_wall: dict[str, list[dict[str, Any]]] = {}
    for kind in ("doors", "windows", "openings"):
        for item in plan.get(kind, []):
            openings_by_wall.setdefault(item["wall_id"], []).append(item)

    pieces: list[dict[str, Any]] = []
    for wall in plan.get("walls", []):
        length = _wall_length(wall)
        if length <= 1e-6:
            continue
        sx, sy = wall["start"]
        dx = (wall["end"][0] - sx) / length
        dy = (wall["end"][1] - sy) / length
        cuts: list[tuple[float, float]] = []
        for op in openings_by_wall.get(wall["id"], []):
            center_t = float(op["position"]) * length
            half_w = 0.5 * float(op["width"])
            lo = max(0.0, center_t - half_w)
            hi = min(length, center_t + half_w)
            if hi - lo > 0.04:
                cuts.append((lo, hi))
        cuts.sort()
        cursor = 0.0
        for lo, hi in cuts:
            if lo - cursor > 0.02:
                pieces.append(
                    {
                        "wall_id": wall["id"],
                        "start": [sx + dx * cursor, sy + dy * cursor],
                        "end": [sx + dx * lo, sy + dy * lo],
                        "thickness": wall["thickness"],
                        "story": wall["story"],
                    }
                )
            cursor = max(cursor, hi)
        if length - cursor > 0.02:
            pieces.append(
                {
                    "wall_id": wall["id"],
                    "start": [sx + dx * cursor, sy + dy * cursor],
                    "end": [sx + dx * length, sy + dy * length],
                    "thickness": wall["thickness"],
                    "story": wall["story"],
                }
            )
    return pieces


def _signed_area(poly: list[list[float]]) -> float:
    if len(poly) < 3:
        return 0.0
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def _convex_hull_area(pts: list[list[float]]) -> float:
    if len(pts) < 3:
        return 0.0
    pts_sorted = sorted((p[0], p[1]) for p in pts)
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts_sorted:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts_sorted):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = [[x, y] for x, y in (lower[:-1] + upper[:-1])]
    return abs(_signed_area(hull))


def finalize_metrics(plan: dict[str, Any]) -> dict[str, Any]:
    plan["wall_pieces"] = compute_wall_pieces(plan)
    pts: list[list[float]] = []
    for w in plan.get("walls", []):
        pts.extend([w["start"], w["end"]])
    for fl in plan.get("floors", []):
        pts.extend(fl["polygon"])
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        plan["bounds"] = [round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)]
    else:
        plan["bounds"] = [0.0, 0.0, 0.0, 0.0]

    floor_area = sum(abs(_signed_area(fl["polygon"])) for fl in plan.get("floors", []))
    if floor_area < 0.25 and pts:
        floor_area = _convex_hull_area(pts)

    total_len = sum(_wall_length(w) for w in plan.get("walls", []))
    dom_deg = math.degrees(dominant_angle(plan.get("walls") or []))
    plan["metrics"] = {
        "wall_count": len(plan.get("walls", [])),
        "door_count": len(plan.get("doors", [])),
        "window_count": len(plan.get("windows", [])),
        "opening_count": len(plan.get("openings", [])),
        "object_count": len(plan.get("objects", [])),
        "total_wall_length_m": round(total_len, 3),
        "floor_area_m2": round(floor_area, 3),
        "dominant_angle_deg": round(dom_deg, 3),
    }
    return plan


# ---------------------------------------------------------------------------
# Multi-room alignment by shared door (openPlan3D scanAlignment.ts style)
# ---------------------------------------------------------------------------

def _plan_centroid(plan: dict[str, Any], story: int = 0) -> tuple[float, float] | None:
    pts = [p for w in plan.get("walls", []) if w["story"] == story for p in (w["start"], w["end"])]
    if not pts:
        return None
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def align_rooms_by_door(
    target_plan: dict[str, Any],
    moving_plan: dict[str, Any],
    target_door_id: str,
    moving_door_id: str,
    *,
    gap_m: float | None = None,
) -> dict[str, Any]:
    """Rigidly align moving_plan onto target_plan so the chosen doors face each other."""
    t_door = next((d for d in target_plan.get("doors", []) if d["id"] == target_door_id), None)
    m_door = next((d for d in moving_plan.get("doors", []) if d["id"] == moving_door_id), None)
    if t_door is None or m_door is None:
        raise ValueError("Selected door ID not found in plan")
    t_wall = next((w for w in target_plan["walls"] if w["id"] == t_door["wall_id"]), None)
    m_wall = next((w for w in moving_plan["walls"] if w["id"] == m_door["wall_id"]), None)
    if t_wall is None or m_wall is None:
        raise ValueError("Parent wall of selected door not found")

    t_dir = _wall_angle(t_wall)
    m_dir = _wall_angle(m_wall)
    tcx, tcy = _hosted_world_center(t_wall, t_door["position"])
    mcx, mcy = _hosted_world_center(m_wall, m_door["position"])

    wall_gap = float(gap_m) if gap_m is not None else 0.5 * (t_wall["thickness"] + m_wall["thickness"])
    # Target wall left-hand unit normal
    t_nx, t_ny = -math.sin(t_dir), math.cos(t_dir)
    # Place moving room on the side of t_wall opposite to target room centroid
    t_cent = _plan_centroid(target_plan, story=t_wall["story"])
    out_sign = 1.0
    if t_cent is not None:
        side = (t_cent[0] - tcx) * t_nx + (t_cent[1] - tcy) * t_ny
        if side > 0:
            out_sign = -1.0
    goal_x = tcx + out_sign * wall_gap * t_nx
    goal_y = tcy + out_sign * wall_gap * t_ny

    # Two candidate opposite/aligned orientations (delta and delta + pi); pick one keeping moving room on out_sign side
    base_rot = t_dir + math.pi - m_dir
    best_transformed = None
    best_side_score = -math.inf
    for extra in (0.0, math.pi):
        rot = base_rot + extra
        ca, sa = math.cos(rot), math.sin(rot)
        rm_x = mcx * ca - mcy * sa
        rm_y = mcx * sa + mcy * ca
        cand = _transform_plan_se2(moving_plan, rot, tx=goal_x - rm_x, ty=goal_y - rm_y)
        m_cent = _plan_centroid(cand, story=m_wall["story"])
        if m_cent is None:
            best_transformed = cand
            break
        score = ((m_cent[0] - tcx) * t_nx + (m_cent[1] - tcy) * t_ny) * out_sign
        if score > best_side_score:
            best_side_score = score
            best_transformed = cand

    assert best_transformed is not None
    # Re-issue IDs to avoid collisions when combining
    merged = json.loads(json.dumps(target_plan))
    existing_wall_ids = {w["id"] for w in merged["walls"]}
    wall_id_map: dict[str, str] = {}
    for w in best_transformed["walls"]:
        old_id = w["id"]
        new_id = old_id if old_id not in existing_wall_ids else f"m_{uuid4().hex[:6]}_{old_id}"
        existing_wall_ids.add(new_id)
        wall_id_map[old_id] = new_id
        w["id"] = new_id
        merged["walls"].append(w)

    for key in ("doors", "windows", "openings"):
        existing_ids = {x["id"] for x in merged.get(key, [])}
        for item in best_transformed.get(key, []):
            item["wall_id"] = wall_id_map.get(item["wall_id"], item["wall_id"])
            if item["id"] in existing_ids:
                item["id"] = f"m_{uuid4().hex[:6]}_{item['id']}"
            existing_ids.add(item["id"])
            merged[key].append(item)

    for key in ("floors", "sections", "objects"):
        merged[key].extend(best_transformed.get(key, []))

    merged["metadata"]["source"] = "door-stitched"
    merged["metadata"]["door_pair"] = [target_door_id, moving_door_id]
    merged["metadata"].pop("T_scene_reference", None)
    return finalize_metrics(merged)


def suggest_door_pair(target_plan: dict[str, Any], moving_plan: dict[str, Any]) -> tuple[str, str] | None:
    """Suggest the closest-width door pair between two RoomPlan rooms."""
    t_doors = target_plan.get("doors") or []
    m_doors = moving_plan.get("doors") or []
    if not t_doors or not m_doors:
        return None
    best_pair = None
    best_diff = math.inf
    for td in t_doors:
        for md in m_doors:
            diff = abs(float(td["width"]) - float(md["width"]))
            if diff < best_diff:
                best_diff = diff
                best_pair = (td["id"], md["id"])
    return best_pair


# ---------------------------------------------------------------------------
# Vector & interchange exports (DXF, SVG, PDF, OpenPlan3D JSON)
# ---------------------------------------------------------------------------

def _wall_polygon(start: list[float], end: list[float], thickness: float) -> list[tuple[float, float]]:
    sx, sy = start
    ex, ey = end
    length = math.hypot(ex - sx, ey - sy)
    if length < 1e-9:
        return []
    nx = -(ey - sy) / length * (0.5 * thickness)
    ny = (ex - sx) / length * (0.5 * thickness)
    return [(sx + nx, sy + ny), (ex + nx, ey + ny), (ex - nx, ey - ny), (sx - nx, sy - ny)]


def export_dxf(plan: dict[str, Any], output: str | Path) -> Path:
    """Export metric 2D floor plan to layered AutoCAD DXF ($INSUNITS = 6 meters)."""
    out_path = Path(output)
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()

    for layer, color in [
        ("WALLS", 7),
        ("WALL_OUTLINES", 8),
        ("DOORS", 3),
        ("WINDOWS", 4),
        ("OPENINGS", 2),
        ("FURNITURE", 5),
        ("DIMENSIONS", 1),
        ("ROOMS", 6),
    ]:
        if layer not in doc.layers:
            doc.layers.add(layer, color=color)

    for w in plan.get("walls", []):
        msp.add_line(tuple(w["start"]), tuple(w["end"]), dxfattribs={"layer": "WALLS"})

    pieces = plan.get("wall_pieces") or compute_wall_pieces(plan)
    for piece in pieces:
        poly = _wall_polygon(piece["start"], piece["end"], piece["thickness"])
        if poly:
            msp.add_lwpolyline(poly, close=True, dxfattribs={"layer": "WALL_OUTLINES"})

    walls_map = {w["id"]: w for w in plan.get("walls", [])}
    for d in plan.get("doors", []):
        pw = walls_map.get(d["wall_id"])
        if pw is None:
            continue
        length = _wall_length(pw)
        if length < 1e-6:
            continue
        ux = (pw["end"][0] - pw["start"][0]) / length
        uy = (pw["end"][1] - pw["start"][1]) / length
        cx, cy = _hosted_world_center(pw, d["position"])
        half = 0.5 * float(d["width"])
        p0 = (cx - half * ux, cy - half * uy)
        p1 = (cx + half * ux, cy + half * uy)
        msp.add_line(p0, p1, dxfattribs={"layer": "DOORS"})
        # Swing leaf + quarter arc
        hinge = p0 if d.get("hinge_left", True) else p1
        ang = math.degrees(math.atan2(uy, ux))
        if not d.get("hinge_left", True):
            ang += 180.0
        sweep = 90.0 if d.get("opens_inward", True) else -90.0
        a0, a1 = min(ang, ang + sweep), max(ang, ang + sweep)
        msp.add_arc(hinge, radius=float(d["width"]), start_angle=a0, end_angle=a1, dxfattribs={"layer": "DOORS"})

    for win in plan.get("windows", []):
        pw = walls_map.get(win["wall_id"])
        if pw is None:
            continue
        length = _wall_length(pw)
        if length < 1e-6:
            continue
        ux = (pw["end"][0] - pw["start"][0]) / length
        uy = (pw["end"][1] - pw["start"][1]) / length
        cx, cy = _hosted_world_center(pw, win["position"])
        half = 0.5 * float(win["width"])
        msp.add_line((cx - half * ux, cy - half * uy), (cx + half * ux, cy + half * uy), dxfattribs={"layer": "WINDOWS"})

    for sec in plan.get("sections", []):
        msp.add_text(sec["label"], height=0.18, dxfattribs={"layer": "ROOMS"}).set_placement(tuple(sec["center"]))

    for obj in plan.get("objects", []):
        corners = obj.get("corners") or []
        if len(corners) >= 3:
            msp.add_lwpolyline([(float(p[0]), float(p[1])) for p in corners], close=True, dxfattribs={"layer": "FURNITURE"})
        if obj.get("center"):
            msp.add_text(str(obj.get("category", "object")), height=0.10, dxfattribs={"layer": "FURNITURE"}).set_placement(
                (float(obj["center"][0]), float(obj["center"][1]))
            )

    for w in plan.get("walls", []):
        length = _wall_length(w)
        if length < 0.25:
            continue
        mx = 0.5 * (w["start"][0] + w["end"][0])
        my = 0.5 * (w["start"][1] + w["end"][1])
        msp.add_text(f"{length:.2f}m", height=0.11, dxfattribs={"layer": "DIMENSIONS"}).set_placement((mx, my))

    doc.saveas(out_path)
    return out_path


def export_svg(plan: dict[str, Any], output: str | Path, width_px: int = 1200, height_px: int = 900) -> Path:
    """Export crisp metric 2D architectural SVG blueprint."""
    out_path = Path(output)
    b = plan.get("bounds") or [0.0, 0.0, 2.0, 2.0]
    min_x, min_y, max_x, max_y = [float(v) for v in b]
    span_x = max(0.5, max_x - min_x)
    span_y = max(0.5, max_y - min_y)
    pad = 64.0
    scale = min((width_px - 2 * pad) / span_x, (height_px - 2 * pad) / span_y)
    ox = (width_px - span_x * scale) * 0.5
    oy = (height_px - span_y * scale) * 0.5

    def sx(x: float) -> float:
        return ox + (x - min_x) * scale

    def sy(y: float) -> float:
        return oy + (y - min_y) * scale

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">',
        '<rect width="100%" height="100%" fill="#0e1216"/>',
    ]
    for fl in plan.get("floors", []):
        pts = " ".join(f"{sx(p[0]):.2f},{sy(p[1]):.2f}" for p in fl["polygon"])
        lines.append(f'<polygon points="{pts}" fill="#17202a" stroke="none"/>')

    for obj in plan.get("objects", []):
        corners = obj.get("corners") or []
        if len(corners) >= 3:
            pts = " ".join(f"{sx(p[0]):.2f},{sy(p[1]):.2f}" for p in corners)
            lines.append(f'<polygon points="{pts}" fill="#3a2f1d" fill-opacity="0.7" stroke="#e2a84b" stroke-width="1.5"/>')
        if obj.get("center"):
            cat = xml_escape.escape(str(obj.get("category", "obj")))
            lines.append(
                f'<text x="{sx(obj["center"][0]):.1f}" y="{sy(obj["center"][1]):.1f}" fill="#f0c878" '
                f'font-family="system-ui, sans-serif" font-size="10" text-anchor="middle">{cat}</text>'
            )

    pieces = plan.get("wall_pieces") or compute_wall_pieces(plan)
    for piece in pieces:
        poly = _wall_polygon(piece["start"], piece["end"], piece["thickness"])
        if poly:
            pts = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in poly)
            lines.append(f'<polygon points="{pts}" fill="#dce6f2" stroke="#8bbce8" stroke-width="1"/>')

    walls_map = {w["id"]: w for w in plan.get("walls", [])}
    for d in plan.get("doors", []):
        pw = walls_map.get(d["wall_id"])
        if pw is None:
            continue
        length = _wall_length(pw)
        if length < 1e-6:
            continue
        ux = (pw["end"][0] - pw["start"][0]) / length
        uy = (pw["end"][1] - pw["start"][1]) / length
        cx, cy = _hosted_world_center(pw, d["position"])
        half = 0.5 * float(d["width"])
        lines.append(
            f'<line x1="{sx(cx - half * ux):.2f}" y1="{sy(cy - half * uy):.2f}" '
            f'x2="{sx(cx + half * ux):.2f}" y2="{sy(cy + half * uy):.2f}" stroke="#46d8ad" stroke-width="3"/>'
        )

    for win in plan.get("windows", []):
        pw = walls_map.get(win["wall_id"])
        if pw is None:
            continue
        length = _wall_length(pw)
        if length < 1e-6:
            continue
        ux = (pw["end"][0] - pw["start"][0]) / length
        uy = (pw["end"][1] - pw["start"][1]) / length
        cx, cy = _hosted_world_center(pw, win["position"])
        half = 0.5 * float(win["width"])
        lines.append(
            f'<line x1="{sx(cx - half * ux):.2f}" y1="{sy(cy - half * uy):.2f}" '
            f'x2="{sx(cx + half * ux):.2f}" y2="{sy(cy + half * uy):.2f}" stroke="#59bfff" stroke-width="3"/>'
        )

    for w in plan.get("walls", []):
        length = _wall_length(w)
        if length < 0.25:
            continue
        mx = sx(0.5 * (w["start"][0] + w["end"][0]))
        my = sy(0.5 * (w["start"][1] + w["end"][1])) - 6
        lines.append(
            f'<text x="{mx:.1f}" y="{my:.1f}" fill="#9fb0c2" font-family="system-ui, sans-serif" '
            f'font-size="11" text-anchor="middle">{length:.2f} m</text>'
        )

    for sec in plan.get("sections", []):
        label = xml_escape.escape(sec["label"])
        lines.append(
            f'<text x="{sx(sec["center"][0]):.1f}" y="{sy(sec["center"][1]):.1f}" fill="#e6edf3" '
            f'font-family="system-ui, sans-serif" font-size="13" font-weight="600" text-anchor="middle">{label}</text>'
        )

    m = plan.get("metrics", {})
    footer = xml_escape.escape(
        f"ScanMerge3D Floor Plan | Area: {m.get('floor_area_m2', 0):.2f} m2 | "
        f"Walls: {m.get('wall_count', 0)} ({m.get('total_wall_length_m', 0):.2f} m) | {COORDINATE_STATUS}"
    )
    lines.append(f'<text x="20" y="{height_px - 18}" fill="#7f8c99" font-family="system-ui, sans-serif" font-size="11">{footer}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def export_pdf(plan: dict[str, Any], output: str | Path) -> Path:
    """Export metric 2D floor plan sheet to PDF using ReportLab."""
    out_path = Path(output)
    page_w, page_h = landscape(A4)
    c = pdf_canvas.Canvas(str(out_path), pagesize=(page_w, page_h))
    margin = 18 * mm
    draw_w = page_w - 2 * margin
    draw_h = page_h - 36 * mm

    b = plan.get("bounds") or [0.0, 0.0, 2.0, 2.0]
    min_x, min_y, max_x, max_y = [float(v) for v in b]
    span_x = max(0.5, max_x - min_x)
    span_y = max(0.5, max_y - min_y)
    scale = min(draw_w / span_x, draw_h / span_y)
    ox = margin + (draw_w - span_x * scale) * 0.5
    oy = 24 * mm + (draw_h - span_y * scale) * 0.5

    def px(x: float) -> float:
        return ox + (x - min_x) * scale

    def py(y: float) -> float:
        return oy + (max_y - y) * scale

    c.setTitle("ScanMerge3D Floor Plan")
    c.setFont("Helvetica-Bold", 12)
    m = plan.get("metrics", {})
    c.drawString(margin, page_h - 14 * mm, "ScanMerge3D Derived 2D Floor Plan")
    c.setFont("Helvetica", 9)
    c.drawString(
        margin,
        12 * mm,
        f"Area: {m.get('floor_area_m2', 0):.2f} m^2 | Walls: {m.get('wall_count', 0)} | "
        f"Total wall length: {m.get('total_wall_length_m', 0):.2f} m | {COORDINATE_STATUS}",
    )

    pieces = plan.get("wall_pieces") or compute_wall_pieces(plan)
    c.setLineWidth(1.0)
    c.setFillColorRGB(0.18, 0.22, 0.27)
    c.setStrokeColorRGB(0.08, 0.10, 0.12)
    for piece in pieces:
        poly = _wall_polygon(piece["start"], piece["end"], piece["thickness"])
        if not poly:
            continue
        path = c.beginPath()
        path.moveTo(px(poly[0][0]), py(poly[0][1]))
        for x, y in poly[1:]:
            path.lineTo(px(x), py(y))
        path.close()
        c.drawPath(path, stroke=1, fill=1)

    walls_map = {w["id"]: w for w in plan.get("walls", [])}
    c.setStrokeColorRGB(0.10, 0.62, 0.45)
    c.setLineWidth(2.0)
    for d in plan.get("doors", []):
        pw = walls_map.get(d["wall_id"])
        if pw is None:
            continue
        length = _wall_length(pw)
        if length < 1e-6:
            continue
        ux = (pw["end"][0] - pw["start"][0]) / length
        uy = (pw["end"][1] - pw["start"][1]) / length
        cx, cy = _hosted_world_center(pw, d["position"])
        half = 0.5 * float(d["width"])
        c.line(px(cx - half * ux), py(cy - half * uy), px(cx + half * ux), py(cy + half * uy))

    c.setStrokeColorRGB(0.18, 0.55, 0.85)
    for win in plan.get("windows", []):
        pw = walls_map.get(win["wall_id"])
        if pw is None:
            continue
        length = _wall_length(pw)
        if length < 1e-6:
            continue
        ux = (pw["end"][0] - pw["start"][0]) / length
        uy = (pw["end"][1] - pw["start"][1]) / length
        cx, cy = _hosted_world_center(pw, win["position"])
        half = 0.5 * float(win["width"])
        c.line(px(cx - half * ux), py(cy - half * uy), px(cx + half * ux), py(cy + half * uy))

    c.setStrokeColorRGB(0.65, 0.45, 0.12)
    c.setFillColorRGB(0.92, 0.85, 0.72)
    c.setLineWidth(1.0)
    for obj in plan.get("objects", []):
        corners = obj.get("corners") or []
        if len(corners) < 3:
            continue
        path = c.beginPath()
        path.moveTo(px(corners[0][0]), py(corners[0][1]))
        for x, y in corners[1:]:
            path.lineTo(px(x), py(y))
        path.close()
        c.drawPath(path, stroke=1, fill=1)

    c.setFillColorRGB(0.15, 0.18, 0.22)
    c.setFont("Helvetica", 7.5)
    for w in plan.get("walls", []):
        length = _wall_length(w)
        if length >= 0.3:
            mx = 0.5 * (w["start"][0] + w["end"][0])
            my = 0.5 * (w["start"][1] + w["end"][1])
            c.drawCentredString(px(mx), py(my) + 4, f"{length:.2f}m")

    c.showPage()
    c.save()
    return out_path


def export_openplan3d_json(plan: dict[str, Any]) -> dict[str, Any]:
    """Export RoomPlan/OpenPlan3D handoff v1 JSON (column-major 4x4 meters)."""
    def _transform(cx: float, cy: float, cz: float, ux: float, uz: float) -> list[float]:
        # Local X = (ux, 0, uz), Local Y = (0, 1, 0), Local Z = (-uz, 0, ux)
        return [
            ux, 0.0, uz, 0.0,
            0.0, 1.0, 0.0, 0.0,
            -uz, 0.0, ux, 0.0,
            cx, cy, cz, 1.0,
        ]

    walls_map = {w["id"]: w for w in plan.get("walls", [])}
    rp_walls = []
    for w in plan.get("walls", []):
        length = _wall_length(w)
        if length < 0.02:
            continue
        ux = (w["end"][0] - w["start"][0]) / length
        uz = (w["end"][1] - w["start"][1]) / length
        cx = 0.5 * (w["start"][0] + w["end"][0])
        cz = 0.5 * (w["start"][1] + w["end"][1])
        h = float(w.get("height", DEFAULT_WALL_HEIGHT_M))
        rp_walls.append(
            {
                "identifier": w["id"],
                "category": {"wall": {}},
                "dimensions": [round(length, 4), round(h, 4), round(float(w["thickness"]), 4)],
                "transform": _transform(cx, 0.5 * h, cz, ux, uz),
                "story": int(w.get("story", 0)),
            }
        )

    def _convert_openings(items: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
        out = []
        for op in items:
            pw = walls_map.get(op["wall_id"])
            if pw is None:
                continue
            length = _wall_length(pw)
            if length < 1e-6:
                continue
            ux = (pw["end"][0] - pw["start"][0]) / length
            uz = (pw["end"][1] - pw["start"][1]) / length
            cx, cz = _hosted_world_center(pw, op["position"])
            h = float(op.get("height", 2.0))
            sill = float(op.get("sill_height", 0.9 if kind == "window" else 0.0))
            rec: dict[str, Any] = {
                "identifier": op["id"],
                "parentIdentifier": pw["id"],
                "dimensions": [float(op["width"]), h, float(pw["thickness"])],
                "transform": _transform(cx, sill + 0.5 * h, cz, ux, uz),
                "story": int(op.get("story", 0)),
            }
            if kind == "door":
                rec["category"] = {"door": {"isOpen": bool(op.get("is_open", False))}}
                rec["style"] = op.get("style", "single")
                rec["hingeLeft"] = bool(op.get("hinge_left", True))
                rec["opensInward"] = bool(op.get("opens_inward", True))
            elif kind == "window":
                rec["category"] = {"window": {}}
                rec["style"] = op.get("style", "fixed")
                rec["sillHeight"] = sill
            else:
                rec["category"] = {"opening": {}}
            out.append(rec)
        return out

    return {
        "openplanHandoffVersion": 1,
        "version": 2,
        "stories": plan.get("stories", [{"index": 0, "name": "Ground"}]),
        "walls": rp_walls,
        "doors": _convert_openings(plan.get("doors", []), "door"),
        "windows": _convert_openings(plan.get("windows", []), "window"),
        "openings": _convert_openings(plan.get("openings", []), "opening"),
        "sections": [
            {"center": [s["center"][0], 0.0, s["center"][1]], "label": s["label"], "displayName": s["label"], "story": int(s.get("story", 0))}
            for s in plan.get("sections", [])
        ],
        "objects": [
            {
                "identifier": o["id"],
                "category": {str(o.get("category", "object")): {}},
                "dimensions": [float(o["size"][0]), float(o["size"][1]), float(o["size"][2])],
                "transform": _transform(
                    float(o["center"][0]),
                    float(o.get("elevation_m", 0.0)) + 0.5 * float(o["size"][1]),
                    float(o["center"][1]),
                    math.cos(float(o.get("yaw_rad", 0.0))),
                    math.sin(float(o.get("yaw_rad", 0.0))),
                ),
                "story": int(o.get("story", 0)),
            }
            for o in plan.get("objects", [])
            if len(o.get("size") or []) >= 3
        ],
    }


# ---------------------------------------------------------------------------
# 3D architectural wall mesh & streaming scene export
# ---------------------------------------------------------------------------

def _append_box(
    verts_out: list[np.ndarray],
    faces_out: list[np.ndarray],
    colors_out: list[np.ndarray],
    v_offset: int,
    p0: tuple[float, float],
    p1: tuple[float, float],
    thickness: float,
    y_bot: float,
    y_top: float,
    rgba: tuple[int, int, int, int],
) -> int:
    if y_top <= y_bot + 1e-4:
        return v_offset
    sx, sz = p0
    ex, ez = p1
    length = math.hypot(ex - sx, ez - sz)
    if length <= 1e-4:
        return v_offset
    nx = -(ez - sz) / length * (0.5 * thickness)
    nz = (ex - sx) / length * (0.5 * thickness)
    pts = np.array(
        [
            [sx + nx, y_bot, sz + nz],
            [ex + nx, y_bot, ez + nz],
            [ex - nx, y_bot, ez - nz],
            [sx - nx, y_bot, sz - nz],
            [sx + nx, y_top, sz + nz],
            [ex + nx, y_top, ez + nz],
            [ex - nx, y_top, ez - nz],
            [sx - nx, y_top, sz - nz],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    ) + v_offset
    cols = np.tile(np.array(rgba, dtype=np.uint8), (8, 1))
    verts_out.append(pts)
    faces_out.append(tris)
    colors_out.append(cols)
    return v_offset + 8


def _object_rgba(category: str) -> tuple[int, int, int, int]:
    cat = category.lower()
    if cat in {"sofa", "chair", "bed"}:
        return (164, 144, 210, 255)
    if cat in {"storage", "refrigerator", "oven", "dishwasher", "washerdryer", "cabinet"}:
        return (148, 178, 206, 255)
    return (214, 170, 106, 255)


def build_wall_mesh_3d(
    plan: dict[str, Any],
    *,
    include_floor: bool = True,
    include_objects: bool = True,
    floor_thickness: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrude detected/straightened walls (and optional furniture boxes) into an ARKit Y-up 3D mesh."""
    walls = plan.get("walls") or []
    if not walls:
        raise ValueError("Floor plan has no walls to extrude into 3D")

    y0 = float((plan.get("metadata") or {}).get("floor_y_m", 0.0))
    openings_by_wall: dict[str, list[tuple[float, float, float, float]]] = {}
    for kind in ("doors", "windows", "openings"):
        for item in plan.get(kind, []):
            pw = next((w for w in walls if w["id"] == item["wall_id"]), None)
            if pw is None:
                continue
            wlen = _wall_length(pw)
            if wlen < 1e-6:
                continue
            center = float(item["position"]) * wlen
            half_w = 0.5 * float(item["width"])
            lo = max(0.0, center - half_w)
            hi = min(wlen, center + half_w)
            if hi - lo <= 0.04:
                continue
            sill = float(item.get("sill_height", 0.9 if kind == "windows" else 0.0))
            op_h = float(item.get("height", 1.2 if kind == "windows" else 2.05))
            openings_by_wall.setdefault(pw["id"], []).append((lo, hi, max(0.0, sill), max(0.1, op_h)))

    verts_out: list[np.ndarray] = []
    faces_out: list[np.ndarray] = []
    colors_out: list[np.ndarray] = []
    v_off = 0
    wall_rgba = (212, 220, 228, 255)
    floor_rgba = (64, 76, 88, 255)

    for wall in walls:
        wlen = _wall_length(wall)
        if wlen < 0.02:
            continue
        sx, sz = float(wall["start"][0]), float(wall["start"][1])
        ux = (float(wall["end"][0]) - sx) / wlen
        uz = (float(wall["end"][1]) - sz) / wlen
        thickness = max(0.04, float(wall.get("thickness", DEFAULT_WALL_THICKNESS_M)))
        height = max(0.5, float(wall.get("height", DEFAULT_WALL_HEIGHT_M)))
        story_y = y0 + float(wall.get("story", 0)) * (height + 0.15)
        y_top = story_y + height

        def pt_at(t: float) -> tuple[float, float]:
            return sx + ux * t, sz + uz * t

        cuts = sorted(openings_by_wall.get(wall["id"], []), key=lambda x: x[0])
        cursor = 0.0
        for lo, hi, sill, op_h in cuts:
            if lo - cursor > 0.02:
                v_off = _append_box(verts_out, faces_out, colors_out, v_off, pt_at(cursor), pt_at(lo), thickness, story_y, y_top, wall_rgba)
            if hi > cursor:
                seg_lo = max(cursor, lo)
                if sill > 0.02:
                    v_off = _append_box(verts_out, faces_out, colors_out, v_off, pt_at(seg_lo), pt_at(hi), thickness, story_y, min(y_top, story_y + sill), wall_rgba)
                header_bot = story_y + sill + op_h
                if y_top - header_bot > 0.02:
                    v_off = _append_box(verts_out, faces_out, colors_out, v_off, pt_at(seg_lo), pt_at(hi), thickness, header_bot, y_top, wall_rgba)
                cursor = max(cursor, hi)
        if wlen - cursor > 0.02:
            v_off = _append_box(verts_out, faces_out, colors_out, v_off, pt_at(cursor), pt_at(wlen), thickness, story_y, y_top, wall_rgba)

    if include_floor:
        floors = plan.get("floors") or []
        if floors:
            for fl in floors:
                poly = fl.get("polygon") or []
                if len(poly) < 3:
                    continue
                fy = y0 + float(fl.get("story", 0)) * (DEFAULT_WALL_HEIGHT_M + 0.15)
                pts2 = np.asarray(poly, dtype=np.float64)
                n = len(pts2)
                top_v = np.column_stack((pts2[:, 0], np.full(n, fy), pts2[:, 1]))
                bot_v = np.column_stack((pts2[:, 0], np.full(n, fy - floor_thickness), pts2[:, 1]))
                cen_top = np.array([[pts2[:, 0].mean(), fy, pts2[:, 1].mean()]], dtype=np.float64)
                cen_bot = np.array([[pts2[:, 0].mean(), fy - floor_thickness, pts2[:, 1].mean()]], dtype=np.float64)
                # Ensure CCW in XZ for upward normals
                area = _signed_area(poly)
                step = 1 if area >= 0 else -1
                tris = []
                c_top_idx = 2 * n
                c_bot_idx = 2 * n + 1
                for i in range(n):
                    j = (i + 1) % n
                    a, b = (i, j) if step > 0 else (j, i)
                    tris.append([c_top_idx, b, a])
                    tris.append([c_bot_idx, n + a, n + b])
                    tris.append([a, b, n + b])
                    tris.append([a, n + b, n + a])
                verts_out.append(np.vstack((top_v, bot_v, cen_top, cen_bot)))
                faces_out.append(np.asarray(tris, dtype=np.int32) + v_off)
                colors_out.append(np.tile(np.array(floor_rgba, dtype=np.uint8), (2 * n + 2, 1)))
                v_off += 2 * n + 2
        else:
            b = plan.get("bounds") or [-1.0, -1.0, 1.0, 1.0]
            cx = 0.5 * (float(b[0]) + float(b[2]))
            cz = 0.5 * (float(b[1]) + float(b[3]))
            sx = max(0.5, float(b[2]) - float(b[0]))
            sz = max(0.5, float(b[3]) - float(b[1]))
            v_off = _append_box(
                verts_out, faces_out, colors_out, v_off,
                (cx - 0.5 * sx, cz), (cx + 0.5 * sx, cz), sz,
                y0 - floor_thickness, y0, floor_rgba,
            )

    if include_objects:
        for obj in plan.get("objects") or []:
            size = obj.get("size") or []
            center = obj.get("center") or []
            if len(size) < 3 or len(center) < 2:
                continue
            dx, dy, dz = float(size[0]), float(size[1]), float(size[2])
            if dx < 0.05 or dy < 0.05 or dz < 0.05:
                continue
            yaw = float(obj.get("yaw_rad", 0.0))
            ux, uz = math.cos(yaw), math.sin(yaw)
            cx, cz = float(center[0]), float(center[1])
            p0 = (cx - 0.5 * dx * ux, cz - 0.5 * dx * uz)
            p1 = (cx + 0.5 * dx * ux, cz + 0.5 * dx * uz)
            story_y = y0 + float(obj.get("story", 0)) * (DEFAULT_WALL_HEIGHT_M + 0.15)
            elev = max(0.0, float(obj.get("elevation_m", 0.0)))
            v_off = _append_box(
                verts_out, faces_out, colors_out, v_off,
                p0, p1, dz, story_y + elev, story_y + elev + dy,
                _object_rgba(str(obj.get("category", "object"))),
            )

    if not verts_out:
        raise ValueError("No 3D wall geometry generated")
    return np.vstack(verts_out), np.vstack(faces_out), np.vstack(colors_out)


def export_glb(plan: dict[str, Any], output: str | Path, *, include_objects: bool = True) -> Path:
    """Export 3D wall+furniture mesh as metric binary GLB with vertex colors."""
    out_path = Path(output)
    out_path.unlink(missing_ok=True)
    verts, faces, colors = build_wall_mesh_3d(plan, include_objects=include_objects)
    origin = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    write_glb(out_path, verts, faces, origin, colors=colors)
    return out_path


def export_ply(plan: dict[str, Any], output: str | Path, *, include_objects: bool = True) -> Path:
    """Export 3D wall+furniture mesh as binary little-endian PLY with vertex colors."""
    out_path = Path(output)
    verts, faces, colors = build_wall_mesh_3d(plan, include_objects=include_objects)
    v_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v_arr = np.empty(len(verts), dtype=v_dtype)
    v_arr["x"] = verts[:, 0].astype("<f4")
    v_arr["y"] = verts[:, 1].astype("<f4")
    v_arr["z"] = verts[:, 2].astype("<f4")
    v_arr["red"] = colors[:, 0]
    v_arr["green"] = colors[:, 1]
    v_arr["blue"] = colors[:, 2]
    f_dtype = np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_arr = np.empty(len(faces), dtype=f_dtype)
    f_arr["n"] = 3
    f_arr["i0"] = faces[:, 0].astype("<i4")
    f_arr["i1"] = faces[:, 1].astype("<i4")
    f_arr["i2"] = faces[:, 2].astype("<i4")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"comment ScanMerge3D derived wall mesh\n"
        f"element vertex {len(verts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")
    out_path.write_bytes(header + v_arr.tobytes() + f_arr.tobytes())
    return out_path


def export_obj(plan: dict[str, Any], output: str | Path, *, include_objects: bool = True) -> Path:
    """Export 3D wall+furniture mesh as Wavefront OBJ (native SceneKit/QuickLook preview on macOS)."""
    out_path = Path(output)
    verts, faces, colors = build_wall_mesh_3d(plan, include_objects=include_objects)
    lines = ["# ScanMerge3D derived 3D wall mesh (metric ARKit Y-up)"]
    for v, c in zip(verts, colors):
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]/255.0:.4f} {c[1]/255.0:.4f} {c[2]/255.0:.4f}")
    for tri in faces:
        lines.append(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_wall_scene(
    plan: dict[str, Any],
    scene_dir: str | Path,
    *,
    reference_session: str | None = None,
    building: str = "",
    floor: str = "",
    room: str = "",
    include_objects: bool = True,
) -> dict[str, Any]:
    """Publish 3D wall+furniture mesh as a ScanMerge streaming scene usable in final composition."""
    scene_dir = Path(scene_dir).resolve()
    scene_dir.parent.mkdir(parents=True, exist_ok=True)
    verts, faces, colors = build_wall_mesh_3d(plan, include_objects=include_objects)
    lo = verts.min(axis=0).tolist()
    hi = verts.max(axis=0).tolist()
    origin = 0.5 * (verts.min(axis=0) + verts.max(axis=0))

    stage = Path(tempfile.mkdtemp(prefix=f".{scene_dir.name}-", dir=scene_dir.parent))
    try:
        glb_name = "tile-0-0-0-lod0.glb"
        glb_path = stage / glb_name
        write_glb(glb_path, verts, faces, origin, colors=colors)
        manifest: dict[str, Any] = {
            "format": "scanmerge-streaming-catalogue",
            "schema_version": 1,
            "scene": {"building": building, "floor": floor, "room": room or scene_dir.name},
            "coordinate_status": COORDINATE_STATUS,
            "straightened": bool((plan.get("metadata") or {}).get("straightened", False)),
            "tiles": [
                {
                    "id": "tile-0-0-0",
                    "bounds_m": [lo, hi],
                    "levels": [
                        {
                            "level": 0,
                            "uri": glb_name,
                            "bytes": glb_path.stat().st_size,
                            "sha256": sha(glb_path),
                            "vertices": int(len(verts)),
                            "triangles": int(len(faces)),
                        }
                    ],
                }
            ],
            "objects": [],
        }
        if reference_session:
            manifest["reference"] = reference_session
        t_ref = (plan.get("metadata") or {}).get("T_scene_reference")
        if t_ref is not None:
            manifest["T_scene_reference"] = t_ref
        atomic_json(stage / "scene.json", manifest)
        if scene_dir.exists():
            shutil.rmtree(scene_dir)
        stage.rename(scene_dir)
        return manifest
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _sample_plan_wall_and_object_points(
    plan: dict[str, Any],
    *,
    include_objects: bool = True,
    spacing: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample dense 3D surface points (plan coordinates) and outward-ish normals for alignment."""
    walls = plan.get("walls") or []
    y0 = float((plan.get("metadata") or {}).get("floor_y_m", 0.0))
    pts: list[np.ndarray] = []
    wall_2d: list[np.ndarray] = []

    for w in walls:
        wlen = _wall_length(w)
        if wlen < 0.05:
            continue
        sx, sz = float(w["start"][0]), float(w["start"][1])
        ex, ez = float(w["end"][0]), float(w["end"][1])
        h = max(0.5, float(w.get("height", DEFAULT_WALL_HEIGHT_M)))
        story_y = y0 + float(w.get("story", 0)) * (h + 0.15)
        n_u = max(2, int(math.ceil(wlen / spacing)) + 1)
        n_y = max(3, int(math.ceil(min(h, 2.2) / max(spacing, 0.25))))
        ts = np.linspace(0.0, 1.0, n_u)
        ys = np.linspace(story_y + 0.35, story_y + min(h - 0.1, 2.1), n_y)
        xs = sx + (ex - sx) * ts
        zs = sz + (ez - sz) * ts
        wall_2d.append(np.column_stack((xs, zs)))
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        gz, _ = np.meshgrid(zs, ys, indexing="ij")
        pts.append(np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())))

    if include_objects:
        for obj in plan.get("objects") or []:
            size = obj.get("size") or []
            center = obj.get("center") or []
            if len(size) < 3 or len(center) < 2:
                continue
            dx, dy, dz = float(size[0]), float(size[1]), float(size[2])
            if dx < 0.1 or dy < 0.1 or dz < 0.1:
                continue
            yaw = float(obj.get("yaw_rad", 0.0))
            u = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float64)
            w_ax = np.array([-math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float64)
            elev = max(0.0, float(obj.get("elevation_m", 0.0)))
            c = np.array([float(center[0]), y0 + elev, float(center[1])], dtype=np.float64)
            nu = max(2, int(math.ceil(dx / spacing)))
            nw = max(2, int(math.ceil(dz / spacing)))
            us = np.linspace(-0.5 * dx, 0.5 * dx, nu)
            ws = np.linspace(-0.5 * dz, 0.5 * dz, nw)
            gu, gw = np.meshgrid(us, ws, indexing="ij")
            top = c[None, :] + np.array([0.0, dy, 0.0]) + gu.ravel()[:, None] * u + gw.ravel()[:, None] * w_ax
            pts.append(top)

    if not pts:
        raise ValueError("Floor plan has no wall or furniture surfaces to align")
    pts_3d = np.vstack(pts)
    pts_2d = np.vstack(wall_2d) if wall_2d else pts_3d[:, [0, 2]]
    return pts_3d, pts_2d


def _fit_4dof(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact closed-form Y-up 4-DoF rigid transform mapping src -> dst."""
    ma = src.mean(axis=0)
    mb = dst.mean(axis=0)
    da = src - ma
    db = dst - mb
    cos_sum = float(np.sum(da[:, 0] * db[:, 0] + da[:, 2] * db[:, 2]))
    sin_sum = float(np.sum(da[:, 2] * db[:, 0] - da[:, 0] * db[:, 2]))
    yaw = math.atan2(sin_sum, cos_sum)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    t = mb - R @ ma
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return yaw, T


def align_capture_to_plan(
    capture_dir: str | Path,
    plan: dict[str, Any],
    *,
    include_objects: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate metric 4-DoF ARKit Y-up transform mapping a capture session onto a 3D plan."""
    import cv2
    from .geometry_merge import sample_session

    cap_pts = sample_session(Path(capture_dir))
    if len(cap_pts) < 100:
        raise ValueError("Capture has too few valid depth points to align with room plan")
    plan_pts3, plan_pts2 = _sample_plan_wall_and_object_points(plan, include_objects=include_objects)

    cap_floor = detect_floor_height(cap_pts)
    plan_floor = float((plan.get("metadata") or {}).get("floor_y_m", 0.0))
    dy = plan_floor - cap_floor

    # Upper wall & furniture band points from capture (exclude flat floor from wall ICP)
    upper = cap_pts[(cap_pts[:, 1] >= cap_floor + 0.55) & (cap_pts[:, 1] <= cap_floor + 2.2)]
    if len(upper) < 80:
        upper = cap_pts[cap_pts[:, 1] >= cap_floor + 0.25]
    elevated = cap_pts[cap_pts[:, 1] >= cap_floor + 0.20]
    cap_vox = voxel_downsample(elevated if len(elevated) >= 120 else cap_pts, voxel_size=0.06)
    cap_up_2d = voxel_downsample(upper, voxel_size=0.08)[:, [0, 2]]

    res_m = 0.14
    pad_px = 4
    p_lo = plan_pts2.min(axis=0) - res_m * pad_px
    p_hi = plan_pts2.max(axis=0) + res_m * pad_px
    pw = max(16, int(math.ceil((p_hi[0] - p_lo[0]) / res_m)) + 1)
    ph = max(16, int(math.ceil((p_hi[1] - p_lo[1]) / res_m)) + 1)
    if pw <= 1200 and ph <= 1200:
        plan_grid = np.zeros((ph, pw), dtype=np.float32)
        px_i = np.clip(np.floor((plan_pts2[:, 0] - p_lo[0]) / res_m).astype(np.int32), 0, pw - 1)
        pz_i = np.clip(np.floor((plan_pts2[:, 1] - p_lo[1]) / res_m).astype(np.int32), 0, ph - 1)
        plan_grid[pz_i, px_i] = 1.0
        plan_grid = cv2.GaussianBlur(plan_grid, (0, 0), sigmaX=1.3, sigmaY=1.3)
    else:
        plan_grid = None

    plan_dom = dominant_angle(plan.get("walls") or [])
    try:
        cap_walls = extract_walls_from_points(cap_pts, voxel_size=0.05, outlier_k=0, detect_objects=False)["walls"]
        cap_dom = dominant_angle(cap_walls) if cap_walls else 0.0
    except ValueError:
        cap_dom = 0.0
    base_yaws = [0.0, cap_dom - plan_dom, plan_dom - cap_dom]
    yaws_tested = []
    for by in base_yaws:
        for k in range(4):
            yaws_tested.append(by + k * (0.5 * math.pi))

    plan_tree = cKDTree(plan_pts3)
    candidates: list[np.ndarray] = []
    p_center_xz = plan_pts2.mean(axis=0)

    for yaw in yaws_tested:
        c, s = math.cos(yaw), math.sin(yaw)
        R2 = np.array([[c, s], [-s, c]], dtype=np.float64)
        rot2 = cap_up_2d @ R2.T
        if plan_grid is not None and len(rot2) >= 20:
            r_lo = rot2.min(axis=0)
            r_hi = rot2.max(axis=0)
            rw = max(4, int(math.ceil((r_hi[0] - r_lo[0]) / res_m)) + 1)
            rh = max(4, int(math.ceil((r_hi[1] - r_lo[1]) / res_m)) + 1)
            if rw <= pw and rh <= ph and rw <= 1200 and rh <= 1200:
                tgrid = np.zeros((rh, rw), dtype=np.float32)
                tx = np.clip(np.floor((rot2[:, 0] - r_lo[0]) / res_m).astype(np.int32), 0, rw - 1)
                tz = np.clip(np.floor((rot2[:, 1] - r_lo[1]) / res_m).astype(np.int32), 0, rh - 1)
                tgrid[tz, tx] = 1.0
                resp = cv2.matchTemplate(plan_grid, tgrid, cv2.TM_CCORR)
                ys_top, xs_top = np.unravel_index(np.argsort(resp.ravel())[-2:], resp.shape)
                for gy, gx in zip(ys_top, xs_top):
                    dx = p_lo[0] + gx * res_m - r_lo[0]
                    dz = p_lo[1] + gy * res_m - r_lo[1]
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :3] = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
                    T[:3, 3] = [dx, dy, dz]
                    candidates.append(T)
                continue
        # Fallback centroid alignment when grid exceeds raster bounds
        delta_xz = p_center_xz - rot2.mean(axis=0)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
        T[:3, 3] = [delta_xz[0], dy, delta_xz[1]]
        candidates.append(T)

    # Subsample capture voxels for fast 4-DoF trimmed ICP refinement
    if len(cap_vox) > 3500:
        idx = np.linspace(0, len(cap_vox) - 1, 3500, dtype=int)
        src_icp = cap_vox[idx]
    else:
        src_icp = cap_vox

    best_score = (-1.0, -1e9)
    best_T = np.eye(4, dtype=np.float64)
    best_rmse = 999.0
    best_overlap = 0.0

    for T0 in candidates:
        T = T0.copy()
        for gate in (0.45, 0.25, 0.18):
            moved = src_icp @ T[:3, :3].T + T[:3, 3]
            dists, nn = plan_tree.query(moved, distance_upper_bound=gate)
            valid = np.flatnonzero(np.isfinite(dists))
            if len(valid) < 40:
                break
            keep = valid[np.argsort(dists[valid])[:max(30, int(0.85 * len(valid)))]]
            _, delta_T = _fit_4dof(moved[keep], plan_pts3[nn[keep]])
            T = delta_T @ T

        final_moved = src_icp @ T[:3, :3].T + T[:3, 3]
        dists, _ = plan_tree.query(final_moved, distance_upper_bound=0.18)
        hits = dists[np.isfinite(dists)]
        overlap = float(len(hits)) / float(len(src_icp))
        rmse = float(np.sqrt(np.mean(hits ** 2))) if len(hits) else 999.0
        score = (round(overlap, 3), -rmse)
        if score > best_score:
            best_score = score
            best_T = T
            best_rmse = rmse
            best_overlap = overlap

    if best_overlap < 0.18:
        raise ValueError(
            f"Capture {Path(capture_dir).name} does not align cleanly with the 3D walls/furniture "
            f"(overlap {best_overlap:.1%}; use the capture that built this plan or align them first)"
        )

    return best_T, {
        "mode": "4dof_wall_icp",
        "overlap_0_18m": round(best_overlap, 4),
        "inlier_rmse_m": round(best_rmse, 4),
        "plan_points": int(len(plan_pts3)),
        "capture_points": int(len(src_icp)),
    }


def texture_wall_scene(
    plan: dict[str, Any],
    captures: list[str | Path],
    *,
    output_glb: str | Path | None = None,
    scene_dir: str | Path | None = None,
    network: dict[str, Any] | None = None,
    include_objects: bool = True,
    atlas_size: int = 1024,
    depth_tolerance: float = 0.08,
    frame_step: int = 2,
    mask_tags: bool = True,
    harmonize: bool = True,
    building: str = "",
    floor: str = "",
    room: str = "",
    tag_mask_mode: str | None = None,
    block_size: int = 256,
) -> dict[str, Any]:
    """Bake multi-view photographic RGB textures onto generated 3D walls & furniture GLB + scene."""
    from .appearance import _load_frame_data
    from .tiles import index_frames, visible
    from .uv_texture import BoundedFrameCache, bake_atlas, build_uv_atlas, normalize_tag_mask_mode

    cap_paths = [Path(c).resolve() for c in captures]
    if not cap_paths:
        raise ValueError("Select at least one capture with RGB/depth photos to texture 3D walls")

    verts, faces, _ = build_wall_mesh_3d(plan, include_objects=include_objects)
    ov, of, ouvs = build_uv_atlas(verts, faces, atlas_size=int(atlas_size))

    meta = plan.get("metadata") or {}
    t_scene_ref = meta.get("T_scene_reference")
    T_plan_meta = np.asarray(t_scene_ref, dtype=np.float64) if t_scene_ref is not None else np.eye(4, dtype=np.float64)

    if network and "T_reference_session" in network:
        ref_name = str(network.get("reference") or cap_paths[0].name)
        ref_cap = next((p for p in cap_paths if p.name == ref_name), cap_paths[0])
        t_ref_map = {k: np.asarray(v, dtype=np.float64) for k, v in network["T_reference_session"].items()}
        submap_corr = network.get("submap_corrections", {})
    else:
        ref_name = cap_paths[0].name
        ref_cap = cap_paths[0]
        t_ref_map = {cap_paths[0].name: np.eye(4, dtype=np.float64)}
        submap_corr = {}

    meta_cap = meta.get("capture")
    if isinstance(meta_cap, str) and meta_cap in t_ref_map:
        T_plan_ref = T_plan_meta @ np.linalg.inv(t_ref_map[meta_cap])
        align_info: dict[str, Any] = {"mode": "exact_plan_metadata", "capture": meta_cap}
    else:
        T_plan_ref, align_info = align_capture_to_plan(ref_cap, plan, include_objects=include_objects)

    plan_network = {
        "ready_for_export": True,
        "T_reference_session": {
            p.name: (T_plan_ref @ t_ref_map.get(p.name, np.eye(4, dtype=np.float64))).tolist()
            for p in cap_paths
        },
        "submap_corrections": submap_corr,
    }
    frames, _ = index_frames(cap_paths, plan_network, max(1, int(frame_step)))
    if not frames:
        raise ValueError("Selected capture(s) have no valid RGB+depth frames for texturing")

    frame_cache = BoundedFrameCache(max_items=24, max_bytes=256 * 1024 * 1024)
    eff_mask_mode = normalize_tag_mask_mode(tag_mask_mode, mask_tags=mask_tags)
    png_bytes, stats = bake_atlas(
        ov,
        of,
        ouvs,
        frames,
        tolerance=float(depth_tolerance),
        atlas_size=int(atlas_size),
        mask_tags=mask_tags,
        harmonize=harmonize,
        tag_mask_mode=eff_mask_mode,
        block_size=int(block_size),
        load_fn=lambda folder, m, w, h, snaps: _load_frame_data(folder, m, w, h, snaps, frame_cache),
        visible_fn=visible,
    )

    origin = 0.5 * (ov.min(axis=0) + ov.max(axis=0))
    if output_glb is not None:
        out_glb = Path(output_glb)
        out_glb.unlink(missing_ok=True)
        write_glb(out_glb, ov, of, origin, uvs=ouvs, texture_png=png_bytes)

    scene_manifest: dict[str, Any] | None = None
    if scene_dir is not None:
        s_dir = Path(scene_dir).resolve()
        s_dir.parent.mkdir(parents=True, exist_ok=True)
        lo = ov.min(axis=0).tolist()
        hi = ov.max(axis=0).tolist()
        stage = Path(tempfile.mkdtemp(prefix=f".{s_dir.name}-", dir=s_dir.parent))
        try:
            glb_name = "tile-0-0-0-lod0.glb"
            glb_path = stage / glb_name
            write_glb(glb_path, ov, of, origin, uvs=ouvs, texture_png=png_bytes)
            scene_manifest = {
                "format": "scanmerge-streaming-catalogue",
                "schema_version": 1,
                "scene": {"building": building, "floor": floor, "room": room or s_dir.name},
                "coordinate_status": COORDINATE_STATUS,
                "straightened": bool(meta.get("straightened", False)),
                "appearance": "depth-checked exposure-harmonized UV atlas on 3D walls & furniture",
                "appearance_mode": "uv",
                "atlas_size": int(atlas_size),
                "reference": ref_name,
                "wall_texture_alignment": align_info,
                "tiles": [
                    {
                        "id": "tile-0-0-0",
                        "bounds_m": [lo, hi],
                        "colored_texels": int(stats["observed_texels"]),
                        "unobserved_texels": int(stats["unobserved_texels"]),
                        "levels": [
                            {
                                "level": 0,
                                "uri": glb_name,
                                "bytes": glb_path.stat().st_size,
                                "sha256": sha(glb_path),
                                "vertices": int(len(ov)),
                                "triangles": int(len(of)),
                            }
                        ],
                    }
                ],
                "objects": [],
            }
            if t_scene_ref is not None:
                scene_manifest["T_scene_reference"] = t_scene_ref
            atomic_json(stage / "scene.json", scene_manifest)
            if s_dir.exists():
                shutil.rmtree(s_dir)
            stage.rename(s_dir)
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    return {
        "stats": {
            "observed_texels": int(stats["observed_texels"]),
            "unobserved_texels": int(stats["unobserved_texels"]),
            "harmonized_frames": int(stats["harmonized_frames"]),
            "atlas_size": int(atlas_size),
        },
        "alignment": align_info,
        "scene": scene_manifest,
    }
