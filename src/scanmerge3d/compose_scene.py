"""Compose reviewed Object Capture machine models with masked room streaming GLB scenes."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from uuid import uuid4
import numpy as np

from .compose import box_parameters, load_object, mask_mesh
from .fusion_metal import usdz_to_glb
from .glb_tiles import TILE_ID, glb_world_bounds, read_glb, write_glb
from .tiles import atomic_json, sha


def _boxes_overlap(bounds_m: list[list[float]], masks: list[tuple[str, dict]]) -> bool:
    t_lo = np.asarray(bounds_m[0], dtype=float)
    t_hi = np.asarray(bounds_m[1], dtype=float)
    for _, mask in masks:
        c, h, R = box_parameters(mask)
        # Oriented box world AABB radius along each global axis
        ext = np.sum(np.abs(R) * h[None, :], axis=1)
        if np.all(c + ext >= t_lo - 1e-6) and np.all(c - ext <= t_hi + 1e-6):
            return True
    return False


def _mask_glb_attributes(vertices, faces, masks, colors=None, uvs=None):
    removed = np.zeros(len(faces), dtype=bool)
    counts = {}
    for object_id, mask in masks:
        c, h, R = box_parameters(mask)
        inside = np.all(np.abs((vertices - c) @ R) < h - 1e-8, axis=1)
        hit = np.all(inside[faces], axis=1)
        counts[object_id] = int(np.count_nonzero(hit & ~removed))
        removed |= hit
    kept = faces[~removed]
    if len(kept) == 0:
        return None, None, None, None, counts
    used, remap = np.unique(kept.ravel(), return_inverse=True)
    new_v = vertices[used]
    new_f = remap.reshape(-1, 3)
    new_c = colors[used] if colors is not None else None
    new_uv = uvs[used] if uvs is not None else None
    return new_v, new_f, new_c, new_uv, counts


def compose_streaming_scene(
    workspace: Path,
    source_scene: Path,
    spec: dict,
    output_scene: Path,
) -> dict:
    """Create a derivative streaming GLB room+machine scene without modifying archival inputs."""
    workspace = Path(workspace).resolve()
    source_scene = Path(source_scene).resolve()
    output_scene = Path(output_scene).resolve()
    if output_scene.exists() or output_scene == source_scene or source_scene in output_scene.parents:
        raise ValueError("Use a new output scene directory outside source scenes")
    if any((workspace / k) == output_scene or (workspace / k) in output_scene.parents for k in ("captures", "objects")):
        raise ValueError("Keep composed scenes outside archival capture and object stores")

    scene_data = json.loads((source_scene / "scene.json").read_text())
    if scene_data.get("format") != "scanmerge-streaming-catalogue" or scene_data.get("schema_version") != 1:
        raise ValueError("Expected complete streaming room scene.json")

    ref = scene_data.get("reference")
    if not ref:
        raise ValueError("Source scene missing reference session")
    cap_manifest = workspace / "captures" / ref / "manifest.json"
    if not cap_manifest.is_file():
        raise ValueError(f"Reference capture manifest not found: {ref}")
    ref_id = json.loads(cap_manifest.read_text()).get("session_id")
    if not ref_id:
        raise ValueError("Reference capture missing session_id")

    if not isinstance(spec.get("review_note"), str) or not spec["review_note"].strip():
        raise ValueError("Scene review note required")
    if not isinstance(spec.get("objects"), list) or not 1 <= len(spec["objects"]) <= 200:
        raise ValueError("Select 1-200 published object versions")

    loaded_objects = []
    seen_ids = set()
    for item in spec["objects"]:
        asset_path, record = load_object(workspace, item, ref, ref_id)
        if record["object_id"] in seen_ids:
            raise ValueError("Duplicate object ID in composition")
        seen_ids.add(record["object_id"])
        loaded_objects.append((asset_path, record))

    t_scene_ref = scene_data.get("T_scene_reference")
    if t_scene_ref is not None:
        m_scene = np.asarray(t_scene_ref, dtype=float)
        if m_scene.shape != (4, 4) or not np.isfinite(m_scene).all():
            raise ValueError("Invalid T_scene_reference transform in base scene")
        r_scene = m_scene[:3, :3]
        if not np.allclose(r_scene.T @ r_scene, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(r_scene), 1.0, atol=1e-6):
            raise ValueError("T_scene_reference must be a proper rigid SE(3) transform")
    else:
        m_scene = np.eye(4, dtype=float)

    def _xform_mask(mask: dict | None) -> dict | None:
        if mask is None or t_scene_ref is None:
            return mask
        c, h, R = box_parameters(mask)
        return {
            "center_m": (m_scene[:3, :3] @ c + m_scene[:3, 3]).tolist(),
            "half_extents_m": h.tolist(),
            "rotation": (m_scene[:3, :3] @ R).tolist(),
        }

    masks = [(rec["object_id"], _xform_mask(rec["mask"])) for _, rec in loaded_objects if rec.get("mask") is not None]
    removed_totals = {key: 0 for key, _ in masks}

    output_scene.parent.mkdir(parents=True, exist_ok=True)
    stage = output_scene.parent / ("." + output_scene.name + "-" + uuid4().hex)
    stage.mkdir()
    try:
        out_objects = []
        for asset_path, rec in loaded_objects:
            glb_name = f"obj-{rec['object_id']}.glb"
            dest_glb = stage / glb_name
            if asset_path.suffix.lower() == ".glb":
                shutil.copyfile(asset_path, dest_glb)
            else:
                usdz_to_glb(asset_path, dest_glb)
            t_placed = (m_scene @ np.asarray(rec["T_reference_model"], dtype=float)).tolist()
            bounds_m = glb_world_bounds(dest_glb, t_placed)
            out_objects.append({
                "object_id": rec["object_id"],
                "version": rec["version"],
                "uri": glb_name,
                "bytes": dest_glb.stat().st_size,
                "sha256": sha(dest_glb),
                "source_asset_sha256": rec["asset_sha256"],
                "T_reference_model": t_placed,
                "bounds_m": bounds_m,
                "checkpoint_rmse_m": rec["checkpoint_rmse_m"],
                "asset_review": rec["asset_review"],
                "mask": _xform_mask(rec.get("mask")),
                "mask_review": rec.get("mask_review"),
            })

        out_tiles = []
        seen_tiles = set()
        for tile in scene_data.get("tiles", []):
            ident = tile["id"]
            if not TILE_ID.fullmatch(ident) or ident in seen_tiles:
                raise ValueError("Invalid room tile ID")
            seen_tiles.add(ident)
            overlaps = bool(masks) and _boxes_overlap(tile["bounds_m"], masks)
            new_levels = []
            masked_any = False
            for lv in tile.get("levels", []):
                src_glb = source_scene / lv["uri"]
                if not src_glb.is_file() or sha(src_glb) != lv["sha256"]:
                    raise ValueError(f"Room GLB checksum mismatch: {lv['uri']}")
                dest_glb = stage / lv["uri"]
                if not overlaps:
                    shutil.copyfile(src_glb, dest_glb)
                    new_levels.append(lv)
                    continue
                v, f, origin, colors, uvs, png = read_glb(src_glb)
                nv, nf, nc, nuv, counts = _mask_glb_attributes(v, f, masks, colors, uvs)
                if lv["level"] == 0:
                    for key, n in counts.items():
                        removed_totals[key] += n
                if nf is None or len(nf) == 0:
                    masked_any = True
                    continue
                if len(nf) != len(f):
                    masked_any = True
                write_glb(dest_glb, nv, nf, origin, colors=nc, uvs=nuv, texture_png=png)
                new_levels.append({
                    **lv,
                    "bytes": dest_glb.stat().st_size,
                    "sha256": sha(dest_glb),
                    "vertices": len(nv),
                    "triangles": len(nf),
                })

            if not new_levels:
                continue
            tile_rec = {**tile, "levels": new_levels}
            if tile.get("observation_uri") and (source_scene / tile["observation_uri"]).is_file():
                shutil.copyfile(source_scene / tile["observation_uri"], stage / tile["observation_uri"])
            out_tiles.append(tile_rec)

        result = {
            **scene_data,
            "composed_from": source_scene.name,
            "review_note": spec["review_note"],
            "removed_triangles_by_object": removed_totals,
            "tiles": out_tiles,
            "objects": out_objects,
        }
        atomic_json(stage / "scene.json", result)
        stage.rename(output_scene)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return result
