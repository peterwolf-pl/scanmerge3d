"""Tile boundary validation, seam detection/welding, ownership verification, and reconstruction provenance (Phase 5.5)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4
import numpy as np
from scipy.spatial import cKDTree

from .fusion import write_mesh
from .spatial_index import AABBTree

FINGERPRINT_VERSION = 2


def compute_reconstruction_fingerprint(
    config: dict,
    tile: dict | None = None,
    backend_provenance: dict | None = None,
) -> str:
    """Compute a deterministic SHA-256 reconstruction fingerprint covering inputs & provenance.

    Guarantees invalidation whenever voxel/tile/halo/confidence/frame_step/backend,
    source capture hashes, session transforms, or submap BA corrections change.
    """
    payload = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "schema_version": config.get("schema_version", 1),
        "origin_m": config.get("origin_m"),
        "cell_shape": config.get("cell_shape"),
        "voxel_m": config.get("voxel_m"),
        "tile_cells": config.get("tile_cells"),
        "halo_cells": config.get("halo_cells"),
        "confidence": config.get("confidence"),
        "min_weight": config.get("min_weight"),
        "frame_step": config.get("frame_step"),
        "sources": config.get("sources"),
        "reference": config.get("reference"),
        "backend": (backend_provenance or {}).get("backend"),
        "profile_id": (config.get("config_provenance") or {}).get("profile_id"),
    }
    if tile is not None:
        payload["tile"] = {
            "id": tile["id"],
            "lo": tile["lo"],
            "hi": tile["hi"],
            "halo_lo": tile["halo_lo"],
            "halo_hi": tile["halo_hi"],
        }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_tile_ownership(
    vertices: np.ndarray,
    faces: np.ndarray,
    tile: dict,
    origin: np.ndarray,
    shape: np.ndarray,
    voxel: float,
    eps: float = 1e-4,
) -> dict:
    """Verify deterministic half-open tile lattice ownership for every triangle."""
    if len(faces) == 0:
        return {"valid": True, "triangles": 0, "out_of_owner_count": 0}
    grid_v = (np.asarray(vertices, float) - np.asarray(origin, float)) / float(voxel)
    centers = grid_v[np.asarray(faces, int)].mean(axis=1)
    lo = np.asarray(tile["lo"], float)
    hi = np.asarray(tile["hi"], float)
    shape_arr = np.asarray(shape, float)
    in_lo = centers >= (lo - eps)
    in_hi = (centers < (hi + eps)) | ((hi == shape_arr) & (centers <= (hi + eps)))
    owned = np.all(in_lo & in_hi, axis=1)
    bad = int(np.count_nonzero(~owned))
    return {"valid": bad == 0, "triangles": int(len(faces)), "out_of_owner_count": bad}


def _shared_boundary_planes(lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray) -> list[tuple[int, float]]:
    shared = []
    for ax in range(3):
        other = [i for i in range(3) if i != ax]
        # Require positive overlapping 2D face area on both orthogonal axes (exclude corner/edge-only diagonal touch).
        if not all(min(hi_a[o], hi_b[o]) - max(lo_a[o], lo_b[o]) > 1e-4 for o in other):
            continue
        if abs(hi_a[ax] - lo_b[ax]) <= 1e-4:
            shared.append((ax, float(hi_a[ax])))
        elif abs(hi_b[ax] - lo_a[ax]) <= 1e-4:
            shared.append((ax, float(hi_b[ax])))
    return shared


def _overlapping_boundary_indices(
    va: np.ndarray, vb: np.ndarray, ax: int, plane_coord: float, slab: float
) -> tuple[np.ndarray, np.ndarray] | None:
    idx_a = np.flatnonzero(np.abs(va[:, ax] - plane_coord) <= slab)
    idx_b = np.flatnonzero(np.abs(vb[:, ax] - plane_coord) <= slab)
    if len(idx_a) == 0 or len(idx_b) == 0:
        return None
    other = [o for o in range(3) if o != ax]
    ov_lo = np.maximum(va[idx_a][:, other].min(axis=0), vb[idx_b][:, other].min(axis=0)) - 1e-4
    ov_hi = np.minimum(va[idx_a][:, other].max(axis=0), vb[idx_b][:, other].max(axis=0)) + 1e-4
    if np.any(ov_hi < ov_lo):
        return None
    idx_a = idx_a[np.all((va[idx_a][:, other] >= ov_lo) & (va[idx_a][:, other] <= ov_hi), axis=1)]
    idx_b = idx_b[np.all((vb[idx_b][:, other] >= ov_lo) & (vb[idx_b][:, other] <= ov_hi), axis=1)]
    if len(idx_a) == 0 or len(idx_b) == 0:
        return None
    return idx_a, idx_b


def check_boundary_consistency(tiles_dir: Path, seam_tolerance_m: float | None = None) -> dict:
    """Detect seam mismatches across adjacent mesh tile boundaries using AABB indexing."""
    from .glb_tiles import read_mesh

    tiles_dir = Path(tiles_dir)
    manifest = json.loads((tiles_dir / "tileset.json").read_text())
    voxel = float(manifest["voxel_m"])
    tol = float(seam_tolerance_m if seam_tolerance_m is not None else max(0.005, 0.75 * voxel))

    mesh_tiles = [t for t in manifest.get("tiles", []) if t.get("state") == "mesh"]
    if len(mesh_tiles) < 2:
        return {
            "checked_pairs": 0,
            "seams_detected": 0,
            "max_boundary_mismatch_m": 0.0,
            "boundary_rms_m": 0.0,
            "tolerance_m": tol,
            "pairs": [],
        }

    aabbs = [(np.asarray(t["bounds_m"][0], float), np.asarray(t["bounds_m"][1], float)) for t in mesh_tiles]
    tree = AABBTree(aabbs)
    adj_pairs = tree.query_pairs(padding=max(1e-4, 0.1 * voxel))

    loaded_meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pairs_report = []
    all_dists = []

    for i, j in adj_pairs:
        ta, tb = mesh_tiles[i], mesh_tiles[j]
        shared_planes = _shared_boundary_planes(aabbs[i][0], aabbs[i][1], aabbs[j][0], aabbs[j][1])
        if not shared_planes:
            continue

        va, _ = loaded_meshes.setdefault(ta["id"], read_mesh(tiles_dir / ta["uri"]))
        vb, _ = loaded_meshes.setdefault(tb["id"], read_mesh(tiles_dir / tb["uri"]))
        if len(va) == 0 or len(vb) == 0:
            continue

        slab = max(1e-3, 0.45 * voxel)
        for ax, plane_coord in shared_planes:
            pair_idx = _overlapping_boundary_indices(va, vb, ax, plane_coord, slab)
            if pair_idx is None:
                continue
            pts_a = va[pair_idx[0]]
            pts_b = vb[pair_idx[1]]
            d_ab, _ = cKDTree(pts_b).query(pts_a, k=1)
            d_ba, _ = cKDTree(pts_a).query(pts_b, k=1)
            paired_d = np.concatenate([d_ab, d_ba])
            max_mm = float(np.max(paired_d))
            rms_mm = float(np.sqrt(np.mean(np.square(paired_d))))
            all_dists.extend(paired_d.tolist())
            seam_outliers = int(np.count_nonzero(paired_d > tol))
            pairs_report.append({
                "a": ta["id"],
                "b": tb["id"],
                "axis": ax,
                "boundary_points_a": int(len(pts_a)),
                "boundary_points_b": int(len(pts_b)),
                "max_mismatch_m": round(max_mm, 5),
                "rms_mismatch_m": round(rms_mm, 5),
                "seam_outliers": seam_outliers,
            })

    max_err = float(max(all_dists)) if all_dists else 0.0
    rms_err = float(np.sqrt(np.mean(np.square(all_dists)))) if all_dists else 0.0
    seams_detected = sum(1 for p in pairs_report if p["seam_outliers"] > 0)
    return {
        "checked_pairs": len(pairs_report),
        "seams_detected": seams_detected,
        "max_boundary_mismatch_m": round(max_err, 5),
        "boundary_rms_m": round(rms_err, 5),
        "tolerance_m": round(tol, 5),
        "pairs": pairs_report,
    }


def weld_tile_seams(tiles_dir: Path, tolerance_m: float | None = None) -> dict:
    """Snap matching boundary vertices across adjacent tile PLYs onto their shared midpoint."""
    from .glb_tiles import read_mesh
    from .tiles import atomic_json, sha

    tiles_dir = Path(tiles_dir)
    tileset_path = tiles_dir / "tileset.json"
    manifest = json.loads(tileset_path.read_text())
    voxel = float(manifest["voxel_m"])
    tol = float(tolerance_m if tolerance_m is not None else min(0.01, 0.35 * voxel))

    mesh_tiles = [t for t in manifest.get("tiles", []) if t.get("state") == "mesh"]
    if len(mesh_tiles) < 2:
        return {"welded_vertices": 0, "updated_tiles": 0}

    aabbs = [(np.asarray(t["bounds_m"][0], float), np.asarray(t["bounds_m"][1], float)) for t in mesh_tiles]
    adj_pairs = AABBTree(aabbs).query_pairs(padding=max(1e-4, 0.1 * voxel))

    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    dirty: set[str] = set()
    welded = 0
    slab = max(1e-3, 0.45 * voxel)

    for _pass in range(3):
        pass_moved = 0
        for i, j in adj_pairs:
            ta, tb = mesh_tiles[i], mesh_tiles[j]
            shared = _shared_boundary_planes(aabbs[i][0], aabbs[i][1], aabbs[j][0], aabbs[j][1])
            if not shared:
                continue

            va, fa = meshes.setdefault(ta["id"], list(read_mesh(tiles_dir / ta["uri"])))  # type: ignore[arg-type]
            vb, fb = meshes.setdefault(tb["id"], list(read_mesh(tiles_dir / tb["uri"])))  # type: ignore[arg-type]
            va = np.asarray(va, dtype=float).copy()
            vb = np.asarray(vb, dtype=float).copy()

            for ax, plane_coord in shared:
                pair_idx = _overlapping_boundary_indices(va, vb, ax, plane_coord, slab)
                if pair_idx is None:
                    continue
                idx_a, idx_b = pair_idx
                dists, nn = cKDTree(vb[idx_b]).query(va[idx_a], k=1)
                close = (dists <= tol) & (dists > 1e-6)
                if np.any(close):
                    ia = idx_a[close]
                    ib = idx_b[nn[close]]
                    mid = 0.5 * (va[ia] + vb[ib])
                    mid[:, ax] = plane_coord
                    va[ia] = mid
                    vb[ib] = mid
                    pass_moved += int(len(ia))
                    dirty.add(ta["id"])
                    dirty.add(tb["id"])
                dists_rev, nn_rev = cKDTree(va[idx_a]).query(vb[idx_b], k=1)
                close_rev = (dists_rev <= tol) & (dists_rev > 1e-6)
                if np.any(close_rev):
                    ib2 = idx_b[close_rev]
                    ia2 = idx_a[nn_rev[close_rev]]
                    mid2 = 0.5 * (va[ia2] + vb[ib2])
                    mid2[:, ax] = plane_coord
                    vb[ib2] = mid2
                    va[ia2] = mid2
                    pass_moved += int(len(ib2))
                    dirty.add(ta["id"])
                    dirty.add(tb["id"])
            meshes[ta["id"]] = (va, fa)
            meshes[tb["id"]] = (vb, fb)
        welded += pass_moved
        if pass_moved == 0:
            break

    if dirty:
        for t in manifest["tiles"]:
            tid = t["id"]
            if tid in dirty:
                v, f = meshes[tid]
                ply_path = tiles_dir / t["uri"]
                tmp_ply = ply_path.with_name(f".{ply_path.name}-{uuid4().hex}")
                try:
                    write_mesh(tmp_ply, v, f)
                    os.replace(tmp_ply, ply_path)
                finally:
                    tmp_ply.unlink(missing_ok=True)
                new_sha = sha(ply_path)
                t["sha256"] = new_sha
                t["welded"] = True
                tile_meta_path = tiles_dir / tid / "tile.json"
                if tile_meta_path.is_file():
                    tmeta = json.loads(tile_meta_path.read_text())
                    tmeta["sha256"] = new_sha
                    tmeta["welded"] = True
                    atomic_json(tile_meta_path, tmeta)
        manifest["seam_welded"] = True
        atomic_json(tileset_path, manifest)

    return {"welded_vertices": welded, "updated_tiles": len(dirty)}
