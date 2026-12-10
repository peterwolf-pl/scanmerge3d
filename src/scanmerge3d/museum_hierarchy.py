"""Hierarchical museum project model, lazy room streaming, and 4-layer hybrid scene composition (Phase 9)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4
import numpy as np

from .compose_scene import compose_streaming_scene
from .refinement_gate import metric_pose
from .tiles import atomic_json

RECONSTRUCTION_LAYERS = (
    "building_context",    # LiDAR floorplan & RoomPlan architectural envelopes
    "room_geometry",       # TSDF + UV textured room tiles
    "machine_assets",      # RealityKit Object Capture machine models
    "mechanical_details",  # Close-range photogrammetry mechanical details
)

COEXISTENCE_MODES = ("replace", "coexist")


def _new_uuid() -> str:
    return str(uuid4())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_se3_list(mat: list | np.ndarray | None) -> list[list[float]]:
    if mat is None:
        return np.eye(4, dtype=float).tolist()
    return metric_pose(mat).tolist()


def _validate_origin(origin: list | tuple | None) -> list[float]:
    if origin is None:
        return [0.0, 0.0, 0.0]
    arr = np.asarray(origin, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError("Local coordinate origin must be a finite 3D vector [x, y, z]")
    return arr.tolist()


def _bounds_intersect(a: list[list[float]] | None, b: list[float] | None) -> bool:
    if a is None or b is None:
        return True
    lo_a, hi_a = np.asarray(a[0], float), np.asarray(a[1], float)
    lo_b, hi_b = np.asarray(b[:3], float), np.asarray(b[3:], float)
    return bool(np.all(hi_a >= lo_b - 1e-6) and np.all(hi_b >= lo_a - 1e-6))


class MuseumHierarchyStore:
    """Atomic, streamed Project -> Building -> Floor -> Room -> Objects repository."""

    def __init__(self, workspace: Path, project_name: str = "Museum of Artistic Books"):
        self.workspace = Path(workspace).resolve()
        self.root = self.workspace / "hierarchy"
        self.rooms_dir = self.root / "rooms"
        self.project_file = self.root / "project.json"
        self.default_project_name = project_name

    def _ensure_project(self) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        self.rooms_dir.mkdir(parents=True, exist_ok=True)
        if self.project_file.is_file() and not self.project_file.is_symlink():
            return json.loads(self.project_file.read_text(encoding="utf-8"))
        proj = {
            "schema_version": 1,
            "uuid": _new_uuid(),
            "name": self.default_project_name,
            "created_at": _now_iso(),
            "buildings": {},
        }
        atomic_json(self.project_file, proj)
        return proj

    def _save_project(self, proj: dict) -> None:
        proj["updated_at"] = _now_iso()
        atomic_json(self.project_file, proj)

    def _room_path(self, room_uuid: str) -> Path:
        if "/" in room_uuid or "\\" in room_uuid or ".." in room_uuid:
            raise ValueError("Invalid room UUID")
        return self.rooms_dir / f"{room_uuid}.json"

    def _load_room(self, room_uuid: str) -> dict:
        rp = self._room_path(room_uuid)
        if not rp.is_file() or rp.is_symlink():
            raise KeyError(f"Room {room_uuid!r} payload not found")
        return json.loads(rp.read_text(encoding="utf-8"))

    def _save_room(self, room_uuid: str, data: dict) -> None:
        data["updated_at"] = _now_iso()
        atomic_json(self._room_path(room_uuid), data)

    def get_index(self) -> dict:
        """Return lightweight hierarchy index without reading individual room payloads into memory."""
        return self._ensure_project()

    def add_building(
        self,
        name: str,
        *,
        building_uuid: str | None = None,
        metric_reference: str = "ARKit/Total-Station metric reference, Y up",
        local_origin_m: list[float] | None = None,
        T_project_building: list | None = None,
        visible: bool = True,
    ) -> dict:
        proj = self._ensure_project()
        buuid = str(building_uuid or _new_uuid())
        rec = {
            "uuid": buuid,
            "name": str(name).strip() or buuid,
            "metric_reference": metric_reference,
            "local_origin_m": _validate_origin(local_origin_m),
            "T_project_building": _validate_se3_list(T_project_building),
            "visible": bool(visible),
            "created_at": _now_iso(),
            "floors": proj["buildings"].get(buuid, {}).get("floors", {}),
        }
        proj["buildings"][buuid] = rec
        self._save_project(proj)
        return rec

    def add_floor(
        self,
        building_uuid: str,
        name: str,
        *,
        floor_uuid: str | None = None,
        elevation_m: float = 0.0,
        local_origin_m: list[float] | None = None,
        T_building_floor: list | None = None,
        visible: bool = True,
    ) -> dict:
        proj = self._ensure_project()
        b = proj["buildings"].get(building_uuid)
        if b is None:
            raise KeyError(f"Unknown building {building_uuid!r}")
        fuuid = str(floor_uuid or _new_uuid())
        rec = {
            "uuid": fuuid,
            "name": str(name).strip() or fuuid,
            "elevation_m": float(elevation_m),
            "local_origin_m": _validate_origin(local_origin_m),
            "T_building_floor": _validate_se3_list(T_building_floor),
            "visible": bool(visible),
            "created_at": _now_iso(),
            "rooms": b["floors"].get(fuuid, {}).get("rooms", {}),
        }
        b["floors"][fuuid] = rec
        self._save_project(proj)
        return rec

    def add_room(
        self,
        building_uuid: str,
        floor_uuid: str,
        name: str,
        *,
        room_uuid: str | None = None,
        local_origin_m: list[float] | None = None,
        T_floor_room: list | None = None,
        bounds_m: list[list[float]] | None = None,
        visible: bool = True,
    ) -> dict:
        proj = self._ensure_project()
        b = proj["buildings"].get(building_uuid)
        if b is None:
            raise KeyError(f"Unknown building {building_uuid!r}")
        f = b["floors"].get(floor_uuid)
        if f is None:
            raise KeyError(f"Unknown floor {floor_uuid!r}")
        ruuid = str(room_uuid or _new_uuid())
        meta = {
            "uuid": ruuid,
            "name": str(name).strip() or ruuid,
            "local_origin_m": _validate_origin(local_origin_m),
            "T_floor_room": _validate_se3_list(T_floor_room),
            "bounds_m": bounds_m,
            "visible": bool(visible),
            "room_file": f"rooms/{ruuid}.json",
            "created_at": _now_iso(),
        }
        f["rooms"][ruuid] = meta
        self._save_project(proj)

        rp = self._room_path(ruuid)
        if not rp.is_file():
            self._save_room(ruuid, {
                "schema_version": 1,
                "uuid": ruuid,
                "building_uuid": building_uuid,
                "floor_uuid": floor_uuid,
                "name": meta["name"],
                "capture_sessions": [],
                "reference_markers": [],
                "room_geometry": [],
                "architectural_elements": [],
                "objects": {},
            })
        return meta

    def attach_room_content(
        self,
        room_uuid: str,
        *,
        capture_sessions: list[dict] | None = None,
        reference_markers: list[dict] | None = None,
        room_geometry_version: dict | None = None,
        architectural_element_version: dict | None = None,
    ) -> dict:
        room = self._load_room(room_uuid)
        if capture_sessions:
            known = {c.get("session_name") for c in room["capture_sessions"]}
            for c in capture_sessions:
                if c.get("session_name") not in known:
                    room["capture_sessions"].append({**c, "uuid": c.get("uuid") or _new_uuid()})
        if reference_markers:
            known_tags = {m.get("tag_id") for m in room["reference_markers"]}
            for m in reference_markers:
                if m.get("tag_id") not in known_tags:
                    room["reference_markers"].append({**m, "uuid": m.get("uuid") or _new_uuid()})
        if room_geometry_version is not None:
            ver = {
                "version_uuid": room_geometry_version.get("version_uuid") or _new_uuid(),
                "layer": "room_geometry",
                "scene_name": room_geometry_version.get("scene_name"),
                "source_tileset_sha256": room_geometry_version.get("source_tileset_sha256"),
                "T_room_geometry": _validate_se3_list(room_geometry_version.get("T_room_geometry")),
                "visible": bool(room_geometry_version.get("visible", True)),
                "lods": list(room_geometry_version.get("lods") or []),
                "provenance": dict(room_geometry_version.get("provenance") or {}),
                "preserved_original": True,
                "recorded_at": _now_iso(),
            }
            room["room_geometry"].append(ver)
        if architectural_element_version is not None:
            ver = {
                "version_uuid": architectural_element_version.get("version_uuid") or _new_uuid(),
                "layer": "building_context",
                "source_type": architectural_element_version.get("source_type", "lidar"),
                "plan_stem": architectural_element_version.get("plan_stem"),
                "T_room_elements": _validate_se3_list(architectural_element_version.get("T_room_elements")),
                "visible": bool(architectural_element_version.get("visible", True)),
                "sha256": architectural_element_version.get("sha256"),
                "recorded_at": _now_iso(),
            }
            room["architectural_elements"].append(ver)
        self._save_room(room_uuid, room)
        return room

    def add_or_update_object(
        self,
        room_uuid: str,
        object_id: str,
        *,
        object_uuid: str | None = None,
        coexistence_mode: str = "coexist",
        local_origin_m: list[float] | None = None,
        T_room_object: list | None = None,
        visible: bool = True,
        object_version: dict | None = None,
        photogrammetry: dict | None = None,
        textures: dict | None = None,
        detail_version: dict | None = None,
        inventory_metadata: dict | None = None,
    ) -> dict:
        if coexistence_mode not in COEXISTENCE_MODES:
            raise ValueError(f"Invalid coexistence_mode {coexistence_mode!r}; expected {COEXISTENCE_MODES}")
        room = self._load_room(room_uuid)
        obj_key = None
        for uid, rec in room["objects"].items():
            if (object_uuid and uid == object_uuid) or rec.get("object_id") == object_id:
                obj_key = uid
                break
        if obj_key is None:
            obj_key = str(object_uuid or _new_uuid())
            obj = {
                "uuid": obj_key,
                "object_id": object_id,
                "visible": bool(visible),
                "coexistence_mode": coexistence_mode,
                "local_origin_m": _validate_origin(local_origin_m),
                "T_room_object": _validate_se3_list(T_room_object),
                "versions": [],
                "photogrammetry": [],
                "textures": [],
                "details": [],
                "inventory_metadata": None,
                "created_at": _now_iso(),
            }
        else:
            obj = room["objects"][obj_key]
            obj["coexistence_mode"] = coexistence_mode
            obj["visible"] = bool(visible)
            if local_origin_m is not None:
                obj["local_origin_m"] = _validate_origin(local_origin_m)
            if T_room_object is not None:
                obj["T_room_object"] = _validate_se3_list(T_room_object)

        if object_version is not None:
            obj["versions"].append({
                "version_uuid": object_version.get("version_uuid") or _new_uuid(),
                "version": object_version.get("version"),
                "layer": "machine_assets",
                "asset_file": object_version.get("asset_file"),
                "asset_sha256": object_version.get("asset_sha256"),
                "lods": list(object_version.get("lods") or []),
                "mask": object_version.get("mask"),
                "provenance": dict(object_version.get("provenance") or {}),
                "recorded_at": _now_iso(),
            })
        if photogrammetry is not None:
            obj["photogrammetry"].append({**photogrammetry, "uuid": photogrammetry.get("uuid") or _new_uuid()})
        if textures is not None:
            obj["textures"].append({**textures, "uuid": textures.get("uuid") or _new_uuid()})
        if detail_version is not None:
            obj["details"].append({
                "version_uuid": detail_version.get("version_uuid") or _new_uuid(),
                "layer": "mechanical_details",
                "name": detail_version.get("name"),
                "uri": detail_version.get("uri"),
                "sha256": detail_version.get("sha256"),
                "T_object_detail": _validate_se3_list(detail_version.get("T_object_detail")),
                "lods": list(detail_version.get("lods") or []),
                "visible": bool(detail_version.get("visible", True)),
                "recorded_at": _now_iso(),
            })
        if inventory_metadata is not None:
            obj["inventory_metadata"] = dict(inventory_metadata)

        room["objects"][obj_key] = obj
        self._save_room(room_uuid, room)
        return obj

    def set_visibility(
        self,
        *,
        visible: bool,
        building_uuid: str | None = None,
        floor_uuid: str | None = None,
        room_uuid: str | None = None,
        object_uuid: str | None = None,
    ) -> dict:
        proj = self._ensure_project()
        if object_uuid and room_uuid:
            room = self._load_room(room_uuid)
            if object_uuid not in room["objects"]:
                raise KeyError(f"Unknown object {object_uuid!r}")
            room["objects"][object_uuid]["visible"] = bool(visible)
            self._save_room(room_uuid, room)
            return {"scope": "object", "uuid": object_uuid, "visible": bool(visible)}
        if room_uuid and building_uuid and floor_uuid:
            proj["buildings"][building_uuid]["floors"][floor_uuid]["rooms"][room_uuid]["visible"] = bool(visible)
            self._save_project(proj)
            return {"scope": "room", "uuid": room_uuid, "visible": bool(visible)}
        if floor_uuid and building_uuid:
            proj["buildings"][building_uuid]["floors"][floor_uuid]["visible"] = bool(visible)
            self._save_project(proj)
            return {"scope": "floor", "uuid": floor_uuid, "visible": bool(visible)}
        if building_uuid:
            proj["buildings"][building_uuid]["visible"] = bool(visible)
            self._save_project(proj)
            return {"scope": "building", "uuid": building_uuid, "visible": bool(visible)}
        raise ValueError("Specify a valid building/floor/room/object target for visibility")

    def stream_selective(
        self,
        *,
        building_uuid: str | None = None,
        floor_uuid: str | None = None,
        room_uuid: str | None = None,
        object_uuids: list[str] | None = None,
        layers: list[str] | None = None,
        bounds_m: list[float] | None = None,
        visible_only: bool = True,
    ) -> dict:
        """Selectively load ONLY requested visible rooms and layers without loading the entire museum."""
        active_layers = set(layers) if layers is not None else set(RECONSTRUCTION_LAYERS)
        invalid_l = active_layers - set(RECONSTRUCTION_LAYERS)
        if invalid_l:
            raise ValueError(f"Unknown layer(s): {sorted(invalid_l)}")

        proj = self._ensure_project()
        obj_filter = set(object_uuids) if object_uuids is not None else None
        streamed_rooms: list[dict] = []
        rooms_loaded = 0
        rooms_skipped = 0

        for buuid, b in proj["buildings"].items():
            if building_uuid and buuid != building_uuid:
                rooms_skipped += sum(len(fl["rooms"]) for fl in b["floors"].values())
                continue
            if visible_only and not b.get("visible", True):
                rooms_skipped += sum(len(fl["rooms"]) for fl in b["floors"].values())
                continue
            T_b = np.asarray(b["T_project_building"], dtype=float)
            for fuuid, fl in b["floors"].items():
                if floor_uuid and fuuid != floor_uuid:
                    rooms_skipped += len(fl["rooms"])
                    continue
                if visible_only and not fl.get("visible", True):
                    rooms_skipped += len(fl["rooms"])
                    continue
                T_bf = np.asarray(fl["T_building_floor"], dtype=float)
                for ruuid, rmeta in fl["rooms"].items():
                    if room_uuid and ruuid != room_uuid:
                        rooms_skipped += 1
                        continue
                    if visible_only and not rmeta.get("visible", True):
                        rooms_skipped += 1
                        continue
                    if bounds_m is not None and not _bounds_intersect(rmeta.get("bounds_m"), bounds_m):
                        rooms_skipped += 1
                        continue

                    # Lazy read ONLY for matched visible room
                    payload = self._load_room(ruuid)
                    rooms_loaded += 1
                    T_fr = np.asarray(rmeta["T_floor_room"], dtype=float)
                    T_building_room = T_bf @ T_fr
                    T_project_room = T_b @ T_building_room

                    out_objects = []
                    masks_active = []
                    for ouid, obj in payload.get("objects", {}).items():
                        if obj_filter is not None and ouid not in obj_filter and obj.get("object_id") not in obj_filter:
                            continue
                        if visible_only and not obj.get("visible", True):
                            continue
                        T_ro = np.asarray(obj["T_room_object"], dtype=float)
                        T_building_obj = T_building_room @ T_ro

                        versions = obj.get("versions", []) if "machine_assets" in active_layers else []
                        details = []
                        if "mechanical_details" in active_layers:
                            for d in obj.get("details", []):
                                if visible_only and not d.get("visible", True):
                                    continue
                                T_od = np.asarray(d["T_object_detail"], dtype=float)
                                details.append({
                                    **d,
                                    "T_building_detail": (T_building_obj @ T_od).tolist(),
                                })
                        if obj.get("coexistence_mode") == "replace" and versions:
                            for vrec in versions[-1:]:
                                if vrec.get("mask"):
                                    masks_active.append({"object_uuid": ouid, "mask": vrec["mask"]})
                        out_objects.append({
                            "uuid": ouid,
                            "object_id": obj["object_id"],
                            "coexistence_mode": obj.get("coexistence_mode", "coexist"),
                            "local_origin_m": obj.get("local_origin_m"),
                            "T_building_object": T_building_obj.tolist(),
                            "versions": versions,
                            "photogrammetry": obj.get("photogrammetry", []),
                            "textures": obj.get("textures", []),
                            "details": details,
                            "inventory_metadata": obj.get("inventory_metadata"),
                        })

                    streamed_rooms.append({
                        "uuid": ruuid,
                        "name": payload["name"],
                        "building_uuid": buuid,
                        "floor_uuid": fuuid,
                        "metric_reference": b.get("metric_reference"),
                        "T_building_room": T_building_room.tolist(),
                        "T_project_room": T_project_room.tolist(),
                        "building_context": payload.get("architectural_elements", []) if "building_context" in active_layers else [],
                        "room_geometry": payload.get("room_geometry", []) if "room_geometry" in active_layers else [],
                        "room_geometry_masks": masks_active,
                        "objects": out_objects,
                    })

        return {
            "schema_version": 1,
            "project_uuid": proj["uuid"],
            "active_layers": sorted(active_layers),
            "rooms_loaded": rooms_loaded,
            "rooms_skipped": rooms_skipped,
            "rooms": streamed_rooms,
        }


def compose_hybrid_room_scene(
    workspace: Path,
    source_scene: Path,
    spec: dict,
    output_scene: Path,
    *,
    coexistence_mode: str = "coexist",
) -> dict:
    """Build a 4-layer hybrid room+machine derivative while preserving all original geometry.

    When `coexistence_mode == 'replace'`, masks overlapping room triangles inside reviewed machine bounds;
    when `coexistence_mode == 'coexist'`, omits destructive masking so lower-resolution room and high-resolution
    machine models coexist explicitly. Original room scene & placements remain untouched in all cases.
    """
    if coexistence_mode not in COEXISTENCE_MODES:
        raise ValueError(f"Invalid coexistence_mode {coexistence_mode!r}")

    effective_spec = json.loads(json.dumps(spec))
    if coexistence_mode == "coexist":
        for obj in effective_spec.get("objects", []):
            obj.pop("mask", None)
            obj.pop("mask_review", None)

    composed = compose_streaming_scene(workspace, source_scene, effective_spec, output_scene)
    composed["hybrid_layers"] = {
        "building_context": spec.get("building_context"),
        "room_geometry": {"source_scene": Path(source_scene).name, "preserved_unmasked_source": True},
        "machine_assets": composed.get("objects", []),
        "mechanical_details": spec.get("mechanical_details", []),
    }
    composed["coexistence_mode"] = coexistence_mode
    atomic_json(Path(output_scene) / "scene.json", composed)
    return composed
