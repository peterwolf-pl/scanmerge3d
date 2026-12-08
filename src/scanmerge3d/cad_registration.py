"""CAD DXF-to-scan calibration, checkpoint validation, and 4-layer visual comparison (Phase 6.2).

Original CAD drawings remain immutable and are treated as uncertain geometric priors
unless independently calibrated and validated with withheld checkpoints.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from .cad import read_plan


def _stats_from_errors(abs_errors: np.ndarray, signed_deltas: np.ndarray | None = None) -> dict:
    if len(abs_errors) == 0:
        return {
            "count": 0,
            "mae_m": None,
            "rmse_m": None,
            "median_m": None,
            "max_m": None,
            "p95_m": None,
        }
    out = {
        "count": int(len(abs_errors)),
        "mae_m": float(np.mean(abs_errors)),
        "rmse_m": float(np.sqrt(np.mean(np.square(abs_errors)))),
        "median_m": float(np.median(abs_errors)),
        "max_m": float(np.max(abs_errors)),
        "p95_m": float(np.percentile(abs_errors, 95)),
    }
    if signed_deltas is not None and len(signed_deltas):
        out["signed_mean_xyz_m"] = np.mean(signed_deltas, axis=0).tolist()
    return out


def _as_3d_cad(pt) -> np.ndarray:
    arr = np.asarray(pt, dtype=float)
    if arr.shape == (2,):
        return np.array([arr[0], 0.0, arr[1]], dtype=float)
    if arr.shape == (3,):
        return arr
    raise ValueError("CAD coordinates must be [x, y] or [x, y, z]")


def _as_3d_scan(pt) -> np.ndarray:
    arr = np.asarray(pt, dtype=float)
    if arr.shape == (2,):
        return np.array([arr[0], 0.0, arr[1]], dtype=float)
    if arr.shape == (3,):
        return arr
    raise ValueError("Scan coordinates must be [x, z] or [x, y, z]")


def validate_cad_transform(T: np.ndarray, *, allow_similarity: bool = False, min_scale: float = 0.01, max_scale: float = 100.0) -> dict:
    """Validate coordinate convention and rigid/similarity constraints on a 4x4 transform."""
    M = np.asarray(T, dtype=float)
    if M.shape != (4, 4) or not np.isfinite(M).all():
        raise ValueError("CAD transform must be a finite 4x4 matrix")
    if not np.allclose(M[3], [0.0, 0.0, 0.0, 1.0], atol=1e-7):
        raise ValueError("CAD transform bottom row must be [0, 0, 0, 1]")

    A = M[:3, :3]
    col_norms = np.linalg.norm(A, axis=0)
    scale = float(np.mean(col_norms))
    if not math.isfinite(scale) or scale <= 1e-9:
        raise ValueError("Degenerate zero-scale CAD transform")
    R = A / scale
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det_r = float(np.linalg.det(R))
    if ortho_err > 1e-4 or det_r <= 0.5:
        raise ValueError("CAD transform contains shear or reflection; expected right-handed SE(3)/Sim(3)")
    if not allow_similarity and abs(scale - 1.0) > 1e-4:
        raise ValueError("Scale change is forbidden for rigid CAD calibration")
    if not min_scale <= scale <= max_scale:
        raise ValueError(f"Similarity scale {scale:.4f} outside permitted range [{min_scale}, {max_scale}]")
    return {
        "valid": True,
        "metric_scale_locked": not allow_similarity,
        "scale": round(scale, 6),
        "orthogonality_fro_error": round(ortho_err, 8),
        "determinant": round(det_r, 6),
        "coordinate_convention": "CAD XY mapped onto right-handed scan Y-up frame",
    }


def register_cad_to_scan(
    controls: list[dict],
    checkpoints: list[dict] | None = None,
    *,
    planar_2d: bool = True,
    allow_similarity: bool = False,
    uncalibrated_drawing: bool = False,
    threshold_m: float = 0.05,
) -> dict:
    """Calibrate CAD drawing coordinates into scan coordinates with independent withheld checkpoints.

    Rigid metric transformations are enforced by default. Similarity scaling requires BOTH
    `allow_similarity=True` AND `uncalibrated_drawing=True`, explicitly marking output as uncalibrated prior fit.
    """
    if allow_similarity and not uncalibrated_drawing:
        raise ValueError(
            "Similarity CAD scaling is only allowed when `uncalibrated_drawing=True` explicitly marks an uncalibrated drawing."
        )
    if len(controls) < 3:
        raise ValueError("At least 3 non-collinear CAD-to-scan control points are required")

    checkpoints = list(checkpoints or [])
    all_records = [*controls, *checkpoints]
    ids = [str(r.get("id", "")).strip() for r in all_records]
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("Control and checkpoint IDs must be non-empty and unique")

    cad_pts = np.array([_as_3d_cad(r.get("cad_xy", r.get("cad_xyz", r.get("cad")))) for r in controls], dtype=float)
    scan_pts = np.array([_as_3d_scan(r.get("scan_xyz", r.get("scan_xz", r.get("scan")))) for r in controls], dtype=float)
    if not np.isfinite(cad_pts).all() or not np.isfinite(scan_pts).all():
        raise ValueError("Non-finite control coordinates")

    if checkpoints:
        cp_cad = np.array([_as_3d_cad(r.get("cad_xy", r.get("cad_xyz", r.get("cad")))) for r in checkpoints], dtype=float)
        cp_scan = np.array([_as_3d_scan(r.get("scan_xyz", r.get("scan_xz", r.get("scan")))) for r in checkpoints], dtype=float)
        if not np.isfinite(cp_cad).all() or not np.isfinite(cp_scan).all():
            raise ValueError("Non-finite checkpoint coordinates")
        # Prevent reusing a fitted control coordinate as an independent checkpoint.
        if len(np.unique(np.round(np.vstack([cad_pts, cp_cad]), 5), axis=0)) != len(cad_pts) + len(cp_cad):
            raise ValueError("Withheld checkpoint duplicates a fitted control point")
    else:
        cp_cad = np.empty((0, 3), dtype=float)
        cp_scan = np.empty((0, 3), dtype=float)

    if planar_2d:
        # Map 2D CAD (x, y) in cad_pts[:, [0, 2]] onto scan horizontal XZ (scan_pts[:, [0, 2]]), keeping vertical mean offset.
        a2 = cad_pts[:, [0, 2]]
        b2 = scan_pts[:, [0, 2]]
        ac = a2 - a2.mean(axis=0)
        bc = b2 - b2.mean(axis=0)
        sv = np.linalg.svd(ac, compute_uv=False)
        if sv[0] <= 1e-9 or (len(sv) > 1 and sv[1] / sv[0] < 0.02):
            raise ValueError("Control points are collinear in the CAD plane")
        u, d, vt = np.linalg.svd(ac.T @ bc)
        sign = np.array([1.0, float(np.sign(np.linalg.det(vt.T @ u.T)) or 1.0)])
        R2 = vt.T @ np.diag(sign) @ u.T
        scale = float(np.dot(d, sign) / np.sum(ac * ac)) if allow_similarity else 1.0
        t2 = b2.mean(axis=0) - scale * (R2 @ a2.mean(axis=0))
        y_off = float(np.mean(scan_pts[:, 1] - scale * cad_pts[:, 1]))

        R3 = np.array([
            [R2[0, 0], 0.0, R2[0, 1]],
            [0.0, 1.0, 0.0],
            [R2[1, 0], 0.0, R2[1, 1]],
        ], dtype=float)
        T = np.eye(4, dtype=float)
        T[:3, :3] = scale * R3
        T[0, 3] = float(t2[0])
        T[1, 3] = y_off
        T[2, 3] = float(t2[1])
    else:
        ac = cad_pts - cad_pts.mean(axis=0)
        bc = scan_pts - scan_pts.mean(axis=0)
        sv = np.linalg.svd(ac, compute_uv=False)
        if sv[0] <= 1e-9 or len(sv) < 3 or sv[2] / sv[0] < 0.015:
            raise ValueError("3D control points lack non-coplanar span")
        u, d, vt = np.linalg.svd(ac.T @ bc)
        sign = np.array([1.0, 1.0, float(np.sign(np.linalg.det(vt.T @ u.T)) or 1.0)])
        R3 = vt.T @ np.diag(sign) @ u.T
        scale = float(np.dot(d, sign) / np.sum(ac * ac)) if allow_similarity else 1.0
        t3 = scan_pts.mean(axis=0) - scale * (R3 @ cad_pts.mean(axis=0))
        T = np.eye(4, dtype=float)
        T[:3, :3] = scale * R3
        T[:3, 3] = t3

    coord_val = validate_cad_transform(T, allow_similarity=allow_similarity)

    def _eval(src_pts: np.ndarray, tgt_pts: np.ndarray, point_ids: list[str]) -> dict:
        if len(src_pts) == 0:
            return {**_stats_from_errors(np.empty(0)), "per_point_m": {}}
        pred = src_pts @ T[:3, :3].T + T[:3, 3]
        if planar_2d:
            # Evaluate planar XZ discrepancy prominently alongside full 3D vector delta
            signed = pred[:, [0, 2]] - tgt_pts[:, [0, 2]]
            abs_err = np.linalg.norm(signed, axis=1)
        else:
            signed = pred - tgt_pts
            abs_err = np.linalg.norm(signed, axis=1)
        return {
            **_stats_from_errors(abs_err, signed),
            "per_point_m": {pid: round(float(e), 5) for pid, e in zip(point_ids, abs_err)},
        }

    ctrl_diag = _eval(cad_pts, scan_pts, ids[: len(controls)])
    cp_diag = _eval(cp_cad, cp_scan, ids[len(controls) :])
    within_threshold = bool(
        (ctrl_diag["max_m"] or 0.0) <= threshold_m
        and (cp_diag["count"] == 0 or (cp_diag["max_m"] or 0.0) <= threshold_m)
    )

    return {
        "schema_version": 1,
        "mode": "uncalibrated_similarity_fit" if allow_similarity else "rigid_metric",
        "cad_disclaimer": "CAD floor plans remain uncertain priors unless calibrated and verified against independent checkpoints.",
        "planar_2d": bool(planar_2d),
        "threshold_m": float(threshold_m),
        "T_scan_cad": T.tolist(),
        "scale_m_per_cad_unit": float(scale),
        "coordinate_validation": coord_val,
        "fitted_control_residuals": ctrl_diag,
        "independent_checkpoint_errors": cp_diag,
        "independent_validation_available": cp_diag["count"] > 0,
        "within_threshold": within_threshold,
    }


def _transform_cad_polylines(cad_data: dict, T_scan_cad: np.ndarray) -> list[dict]:
    R2 = T_scan_cad[:3, :3]
    tx, tz = float(T_scan_cad[0, 3]), float(T_scan_cad[2, 3])
    out = []
    for pl in cad_data.get("polylines", []):
        pts = np.asarray(pl.get("points", []), dtype=float)
        if len(pts) < 2:
            continue
        p3 = np.column_stack([pts[:, 0], np.zeros(len(pts)), pts[:, 1]])
        q = p3 @ R2.T
        q[:, 0] += tx
        q[:, 2] += tz
        out.append({
            "layer": pl.get("layer", "0"),
            "points_xz": np.column_stack([q[:, 0], q[:, 2]]).tolist(),
        })
    return out


def build_cad_visual_comparison(
    cad_path: Path | None = None,
    *,
    cad_data: dict | None = None,
    T_scan_cad: np.ndarray | list | None = None,
    lidar_floorplan: dict | None = None,
    roomplan_model: dict | None = None,
    reconstruction_scene: dict | None = None,
) -> dict:
    """Build synchronized 2D plan comparison across CAD prior, LiDAR floorplan, RoomPlan, and TSDF reconstruction."""
    cad_loaded = cad_data
    if cad_loaded is None and cad_path is not None and Path(cad_path).is_file():
        cad_loaded = read_plan(cad_path)

    T = np.asarray(T_scan_cad, dtype=float) if T_scan_cad is not None else np.eye(4, dtype=float)
    layers: dict[str, dict] = {}

    if cad_loaded is not None:
        cad_lines = _transform_cad_polylines(cad_loaded, T)
        layers["cad_original"] = {
            "label": "Original CAD Plan (Registered Prior)" if T_scan_cad is not None else "Original CAD Plan (Unregistered)",
            "status": "prior_only",
            "polyline_count": len(cad_lines),
            "polylines": cad_lines,
        }

    if lidar_floorplan is not None:
        lidar_walls = []
        for w in lidar_floorplan.get("walls", []):
            s, e = w.get("start"), w.get("end")
            if s and e and len(s) >= 2 and len(e) >= 2:
                lidar_walls.append({"id": w.get("id"), "points_xz": [[float(s[0]), float(s[1])], [float(e[0]), float(e[1])]]})
        layers["lidar_derived"] = {
            "label": "LiDAR-Derived Floorplan Geometry",
            "wall_count": len(lidar_walls),
            "polylines": lidar_walls,
        }

    if roomplan_model is not None:
        rp_walls = []
        for w in roomplan_model.get("walls", []):
            s, e = w.get("start"), w.get("end")
            if s and e and len(s) >= 2 and len(e) >= 2:
                rp_walls.append({"id": w.get("id"), "points_xz": [[float(s[0]), float(s[1])], [float(e[0]), float(e[1])]]})
        layers["roomplan"] = {
            "label": "RoomPlan Geometry",
            "wall_count": len(rp_walls),
            "polylines": rp_walls,
        }

    if reconstruction_scene is not None:
        tile_boxes = []
        for t in reconstruction_scene.get("tiles", []):
            b = t.get("bounds_m")
            if b and len(b) == 2:
                x0, z0 = float(b[0][0]), float(b[0][2])
                x1, z1 = float(b[1][0]), float(b[1][2])
                tile_boxes.append({
                    "id": t.get("id"),
                    "points_xz": [[x0, z0], [x1, z0], [x1, z1], [x0, z1], [x0, z0]],
                })
        if not tile_boxes:
            verts = np.asarray(reconstruction_scene.get("mesh", {}).get("vertices", []), dtype=float)
            if len(verts) >= 2 and verts.ndim == 2 and verts.shape[1] >= 3:
                lo = verts.min(axis=0)
                hi = verts.max(axis=0)
                tile_boxes.append({
                    "id": "mesh_bounds",
                    "points_xz": [[float(lo[0]), float(lo[2])], [float(hi[0]), float(lo[2])], [float(hi[0]), float(hi[2])], [float(lo[0]), float(hi[2])], [float(lo[0]), float(lo[2])]],
                })
        layers["registered_reconstruction"] = {
            "label": "Registered Reconstruction Bounds/Tiles",
            "tile_count": len(tile_boxes),
            "polylines": tile_boxes,
        }

    # Compute overall XZ discrepancy between CAD polylines and LiDAR/RoomPlan wall segments if both present
    discrepancy_summary = None
    ref_walls = layers.get("lidar_derived", {}).get("polylines") or layers.get("roomplan", {}).get("polylines")
    if "cad_original" in layers and ref_walls:
        from scipy.spatial import cKDTree
        cad_pts_list = [pt for pl in layers["cad_original"]["polylines"] for pt in pl["points_xz"]]
        ref_pts_list = [pt for pl in ref_walls for pt in pl["points_xz"]]
        if cad_pts_list and ref_pts_list:
            d, _ = cKDTree(np.asarray(ref_pts_list, float)).query(np.asarray(cad_pts_list, float), k=1)
            discrepancy_summary = _stats_from_errors(d)

    return {
        "schema_version": 1,
        "T_scan_cad": T.tolist(),
        "layers": layers,
        "cad_to_lidar_vertex_discrepancy": discrepancy_summary,
    }
