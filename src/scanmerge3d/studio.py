"""Local-only reconstruction studio. Source captures are never modified."""
import argparse
from collections import OrderedDict
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from .aggregate import aggregate_aligned_clouds, sample_aligned_clouds
from . import object_take
from .appearance import export as export_colored_scene
from .assets import list_assets, publish as publish_asset
from .calibration import load_calibration, save_calibration
from .capture import extract
from .capture_settings import validate_capture_settings
from .compose_scene import compose_streaming_scene
from .estimator import estimate_reconstruction_workload
from .exporters import ALL_EXPORT_FORMATS, export_scene_bundle
from .external_camera_textures import (
    DATASET_NAME_RE,
    bake_external_photos_onto_scene,
    import_external_camera_photos,
    redetect_external_dataset_tags,
)
from .field_validation import create_two_room_protocol_template, evaluate_two_room_validation
from .fusion_metal import find_objectcapture_worker, metal_capability
from .gaussian_splats import build_experimental_splats, load_splat_preview_bytes
from .geometry_merge import GeometryRejected, MAX_MANUAL_PAIRS, MIN_MANUAL_PAIRS, register_geometry, sample_session
from .inventory_baza import ReadOnlyInventoryAdapter
from .job_store import JobCancelledError, JobPausedError, PersistentJobStore
from .layout import frame_directories
from .lod import export_lod
from .marker_network import build_connectivity_graph
from .museum_hierarchy import MuseumHierarchyStore, compose_hybrid_room_scene
from .refinement_gate import apply_submap_proposal, metric_pose, validate_saved_network
from .registration import align_tags, rigid_fit, transform_points
from .streaming_planner import SpatialSceneStreamer
from .network import register_network
from .reconstruction_profiles import OPERATION_MODES, list_profiles_payload, resolve_reconstruction_profile
from .uv_texture import BakingCancelledError, evaluate_metal_texturing, normalize_tag_mask_mode
from .registry import Registry
from .pointcloud import VERTEX, export_capture
from .cad import read_plan
from .cad_registration import build_cad_visual_comparison, register_cad_to_scan
from .capture_import import CaptureImportManager
from .diagnostics import collect_system_diagnostics
from .floorplan import (
    align_rooms_by_door,
    export_dxf,
    export_glb,
    export_obj,
    export_openplan3d_json,
    export_pdf,
    export_ply,
    export_svg,
    export_wall_scene,
    extract_plan_from_capture,
    parse_roomplan,
    straighten_furniture,
    straighten_plan,
    suggest_door_pair,
    texture_wall_scene,
)
from .preview import estimate_bounds, sample_capture, sample_capture_vertices, sample_ply
from .refine import check_tags, refine
from .quality import inspect_capture
from .scenes import NAME as SCENE_NAME, mount_scenes
from .submap_ba import hierarchical_optimize_submaps, optimize_submaps
from .tiles import extend_tiles, run as run_tiles, sha as file_sha
from .validation_workspace import ValidationWorkspace, generate_validation_report

JOB_ID = re.compile(r"[0-9a-f]{32}")

class NetworkRequest(BaseModel):
    reference: str | None = None
    sessions: list[str]
    allow_assisted: bool = False
    bundle_adjust: bool = True
    base_job: str | None = None
    checkpoints: list[dict] = []
    ba_level: Literal["submap", "session", "room", "floor", "building"] = "session"
    adaptive_submaps: bool = False
    frames_per_submap: int = Field(default=25, ge=5, le=120)
    interpolate_submaps: bool = False


class CADRegisterRequest(BaseModel):
    plan_name: str | None = None
    meters_per_unit: float | None = None
    controls: list[dict]
    checkpoints: list[dict] = []
    planar_2d: bool = True
    allow_similarity: bool = False
    uncalibrated_drawing: bool = False
    threshold_mm: float = 50.0


class CADCompareRequest(BaseModel):
    plan_name: str | None = None
    meters_per_unit: float | None = None
    T_scan_cad: list[list[float]] | None = None
    lidar_floorplan_stem: str | None = None
    roomplan_name: str | None = None
    scene_name: str | None = None


class ValidationReportRequest(BaseModel):
    network_job: str | None = None
    cad_registration: dict | None = None

PreviewIndex = Annotated[int, Field(strict=True, ge=0, lt=100_000)]


class ManualPreviewSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    capture: str
    preview_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    indices: list[PreviewIndex] = Field(min_length=MIN_MANUAL_PAIRS, max_length=MAX_MANUAL_PAIRS)


class ManualMergeStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    moving: ManualPreviewSelection
    reference: ManualPreviewSelection


class MergeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workspace: str
    reference: str
    sessions: list[str]
    refine: bool = True
    mode: Literal["apriltag", "geometry"] = "apriltag"
    manual_start: ManualMergeStart | None = None

class ReconstructRequest(BaseModel):
    sessions: list[str] = []
    scene_name: str
    profile: str | None = None
    operation_mode: str = "full"
    voxel_mm: float = 20.0
    tile_cells: int | None = None
    halo_cells: int | None = None
    frame_step: int = 1
    min_confidence: int | None = None
    colorize: bool = True
    appearance_mode: str = "uv"
    atlas_size: int = 1024
    mask_tags: bool = True
    tag_mask_mode: str | None = None
    block_size: int = 256
    harmonize: bool = True
    white_balance: bool = True
    multi_band: bool = False
    compress_ktx2: bool = False
    bundle_adjust: bool = True
    tsdf_backend: str = "auto"
    weld_seams: bool = False
    network_job: str | None = None
    base_scene: str | None = None
    building: str = ""
    floor: str = ""
    room: str = ""
    bounds: list[float] | None = None


class EstimateRequest(BaseModel):
    sessions: list[str] = []
    profile: str | None = None
    operation_mode: str = "full"
    voxel_mm: float = 20.0
    tile_cells: int | None = None
    halo_cells: int | None = None
    frame_step: int = 1
    min_confidence: int | None = None
    colorize: bool = True
    appearance_mode: str = "uv"
    atlas_size: int = 1024
    bundle_adjust: bool = True
    tsdf_backend: str = "auto"
    network_job: str | None = None
    base_scene: str | None = None
    room: str = ""
    bounds: list[float] | None = None

class PublishAssetRequest(BaseModel):
    object_id: str
    reference_session: str
    asset_job: str | None = None
    asset_path: str | None = None
    controls: list[dict]
    checkpoints: list[dict]
    review_note: str
    threshold_mm: float = 15.0
    metric: bool = False

class ComposeObjectItem(BaseModel):
    object_id: str
    version: str
    mask: dict | None = None
    mask_review: str | None = None

class ComposeSceneRequest(BaseModel):
    base_scene: str
    scene_name: str
    objects: list[ComposeObjectItem]
    review_note: str
    coexistence_mode: Literal["replace", "coexist"] = "replace"
    building_context: dict | None = None
    mechanical_details: list[dict] = []


class HierarchyBuildingRequest(BaseModel):
    name: str
    building_uuid: str | None = None
    metric_reference: str = "ARKit/Total-Station metric reference, Y up"
    local_origin_m: list[float] | None = None
    T_project_building: list | None = None
    visible: bool = True


class HierarchyFloorRequest(BaseModel):
    building_uuid: str
    name: str
    floor_uuid: str | None = None
    elevation_m: float = 0.0
    local_origin_m: list[float] | None = None
    T_building_floor: list | None = None
    visible: bool = True


class HierarchyRoomRequest(BaseModel):
    building_uuid: str
    floor_uuid: str
    name: str
    room_uuid: str | None = None
    local_origin_m: list[float] | None = None
    T_floor_room: list | None = None
    bounds_m: list[list[float]] | None = None
    visible: bool = True


class HierarchyObjectRequest(BaseModel):
    room_uuid: str
    object_id: str
    object_uuid: str | None = None
    coexistence_mode: Literal["replace", "coexist"] = "coexist"
    local_origin_m: list[float] | None = None
    T_room_object: list | None = None
    visible: bool = True
    object_version: dict | None = None
    photogrammetry: dict | None = None
    textures: dict | None = None
    detail_version: dict | None = None
    inventory_id: str | None = None
    inventory_metadata: dict | None = None


class HierarchyVisibilityRequest(BaseModel):
    visible: bool
    building_uuid: str | None = None
    floor_uuid: str | None = None
    room_uuid: str | None = None
    object_uuid: str | None = None


class HierarchyStreamRequest(BaseModel):
    building_uuid: str | None = None
    floor_uuid: str | None = None
    room_uuid: str | None = None
    object_uuids: list[str] | None = None
    layers: list[str] | None = None
    bounds_m: list[float] | None = None
    visible_only: bool = True


class SceneExportRequest(BaseModel):
    formats: list[str] | None = None
    output_name: str | None = None
    section_axis: Literal["x", "y", "z"] = "y"
    section_coord_m: float = 0.0


class StreamPlanRequest(BaseModel):
    eye: list[float]
    target: list[float]
    viewport_height: int = 720
    aspect: float = 16.0 / 9.0
    fov_deg: float = 60.0
    max_sse_px: float = 2.5
    memory_budget_bytes: int = 384 * 1024 * 1024
    max_assets: int = 48


class ExperimentalSplatsRequest(BaseModel):
    name: str
    sessions: list[str] = []
    network_job: str | None = None
    frame_step: int = 2
    max_gaussians: int = 120_000
    min_confidence: int = 2


class ExternalPhotosImportRequest(BaseModel):
    dataset_name: str
    paths: list[str]
    reference_session: str | None = None
    network_job: str | None = None
    fov_deg: float = 60.0
    max_reproj_rmse_px: float = 8.0


class ExternalPhotosDetectRequest(BaseModel):
    reference_session: str | None = None
    network_job: str | None = None
    max_reproj_rmse_px: float = 8.0


class ExternalPhotosBakeRequest(BaseModel):
    target_scene: str
    output_scene: str
    atlas_size: int = 2048
    block_size: int = 256
    tag_mask_mode: Literal["archival", "prefer_clean", "strict_clean"] = "prefer_clean"
    white_balance: bool = True
    harmonize: bool = True
    multi_band: bool = False
    compress_ktx2: bool = False
    depth_tolerance_m: float = 0.08

class MarkerInput(BaseModel):
    tag_id: int
    measured_size_m: float
    floor: str = ""
    room: str = ""
    x_m: float | None = None
    y_m: float | None = None
    z_m: float | None = None
    yaw_deg: float | None = None
    note: str = ""
    is_checkpoint: bool = False

class Pair(BaseModel):
    source: str
    target: str
    allow_assisted: bool = False
    use_icp: bool = False
    mode: Literal["apriltag", "geometry"] = "apriltag"
    manual_start: ManualMergeStart | None = None

class PhotoRequest(BaseModel):
    folder: str
    kind: Literal['legacy', 'take'] = 'legacy'
    workspace: str | None = None
    detail: str = "full"

class CalibrationInput(BaseModel):
    distortion: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0]
    T_rgb_depth: list[list[float]] | None = None
    device_model: str = ""
    source: str = "manual"

class FloorPlanGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_kind: Literal["capture", "roomplan"]
    source_name: str
    output_name: str = ""
    straighten: bool = True
    align_dominant: bool = True
    ortho_snap_deg: float = Field(default=8.0, ge=0.0, le=25.0)
    endpoint_snap_m: float = Field(default=0.08, ge=0.0, le=0.30)
    merge_collinear: bool = True
    voxel_size: float = Field(default=0.025, ge=0.01, le=0.10)
    outlier_k: int = Field(default=8, ge=0, le=24)
    detect_objects: bool = True
    straighten_objects: bool = True
    object_snap_deg: float = Field(default=15.0, ge=0.0, le=45.0)
    object_wall_snap_m: float = Field(default=0.10, ge=0.0, le=0.35)
    include_objects_3d: bool = True
    save_scene: bool = True
    scene_name: str = ""
    reference_session: str = ""
    texture_photos: bool = False
    atlas_size: int = Field(default=1024, ge=256, le=4096)
    network_job: str | None = None

class FloorPlanStitchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_plan: str
    moving_plan: str
    target_door_id: str | None = None
    moving_door_id: str | None = None
    output_name: str = ""
    straighten: bool = True
    ortho_snap_deg: float = Field(default=8.0, ge=0.0, le=25.0)
    straighten_objects: bool = True
    object_snap_deg: float = Field(default=15.0, ge=0.0, le=45.0)
    object_wall_snap_m: float = Field(default=0.10, ge=0.0, le=0.35)
    include_objects_3d: bool = True
    save_scene: bool = True
    scene_name: str = ""
    reference_session: str = ""

class StraightenObjectsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    object_snap_deg: float = Field(default=15.0, ge=0.0, le=45.0)
    object_wall_snap_m: float = Field(default=0.10, ge=0.0, le=0.35)
    include_objects_3d: bool = True
    save_scene: bool = True
    scene_name: str = ""
    reference_session: str = ""


class TextureFloorPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_session: str = ""
    network_job: str | None = None
    atlas_size: int = Field(default=1024, ge=256, le=4096)
    depth_tolerance_mm: float = Field(default=80.0, ge=20.0, le=250.0)
    frame_step: int = Field(default=2, ge=1, le=8)
    include_objects_3d: bool = True
    mask_tags: bool = True
    tag_mask_mode: str | None = None
    block_size: int = 256
    harmonize: bool = True
    scene_name: str = ""

def create_app(workspace, objectcapture_worker=None):
    root = Path(workspace).resolve()
    scans = root / "captures"
    output = root / "results"
    scans.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=True)
    plans = root / "plans"
    plans.mkdir(exist_ok=True)
    photos = root / "photos"
    photos.mkdir(exist_ok=True)
    worker = Path(objectcapture_worker).expanduser().resolve() if objectcapture_worker else None
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    executor = ThreadPoolExecutor(max_workers=1)
    job_store = PersistentJobStore(output / "jobs.db")
    job_store.recover_interrupted_jobs()
    jobs = {}
    job_events = {}
    registry_db = Registry(root / "markers.sqlite3")
    validation_db = ValidationWorkspace(root / "validation_measurements.json")
    hierarchy_db = MuseumHierarchyStore(root)
    inventory_adapter = ReadOnlyInventoryAdapter(store_path=root / "inventory_adapter.json")
    import_manager = CaptureImportManager(root)

    def _sync_create_job(job_id: str, *, kind: str, payload: dict | None = None, **extra):
        rec = job_store.create_job(job_id, kind=kind, state=extra.get("state", "queued"), stage=extra.get("stage", "Queued"), payload=payload, meta=extra)
        jobs[job_id] = rec
        from threading import Event
        job_events[job_id] = {"cancel": Event(), "pause": Event(), "kill": Event(), "processes": []}
        return rec

    def _register_process(job_id: str, proc) -> None:
        with lock:
            evs = job_events.get(job_id)
            if evs is not None:
                evs.setdefault("processes", []).append(proc)

    def _unregister_process(job_id: str, proc) -> None:
        with lock:
            evs = job_events.get(job_id)
            if evs is not None and proc in evs.get("processes", []):
                evs["processes"].remove(proc)

    def _check_job_control(job_id: str) -> None:
        evs = job_events.get(job_id)
        if evs is not None:
            if evs["cancel"].is_set() or evs.get("kill", evs["cancel"]).is_set():
                raise JobCancelledError("Cancelled by operator")
            if evs["pause"].is_set():
                raise JobPausedError("Paused by operator at checkpoint")

    def load_registry():
        markers = registry_db.as_capture_registry()
        if markers["markers"]:
            return markers
        return json.loads((root / "measured-markers.json").read_text())
    lock = Lock()

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        from starlette.responses import JSONResponse
        if request.headers.get("host") not in {"127.0.0.1:8765", "localhost:8765", "testserver"}:
            return JSONResponse({"detail":"Invalid host"}, status_code=403)
        if request.method != "GET" and request.headers.get("origin") not in {
            "http://127.0.0.1:8765", "http://localhost:8765"}:
            return JSONResponse({"detail":"Invalid origin"}, status_code=403)
        return await call_next(request)

    def scan(name):
        p = scans / name
        if not name.endswith(".scanmerge") or Path(name).name != name or p.is_symlink() or not p.is_dir():
            raise ValueError("Invalid capture name")
        return p

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / "studio.html").read_text()

    @app.get("/studio-scene.js")
    def scene_js():
        return FileResponse(Path(__file__).parent / "studio-scene.js", media_type="application/javascript")

    mount_scenes(app,root)

    @app.get("/studio-visual.js")
    def visual_js():
        return FileResponse(Path(__file__).parent / "studio-visual.js", media_type="application/javascript")

    preview_cache = OrderedDict()

    def _completed_job_dir(job: str):
        if not JOB_ID.fullmatch(job):
            raise HTTPException(404)
        with lock:
            if job in jobs:
                if jobs[job]["state"] != "complete":
                    raise HTTPException(404)
        folder = output / job
        if folder.is_symlink() or not folder.is_dir():
            raise HTTPException(404)
        return folder

    @app.get("/api/scans/{name}/quality")
    def capture_quality(name: str):
        try:
            return inspect_capture(scan(name))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(400,str(exc))

    def manual_preview(p):
        # Do not bind point indices to the ordinary display cache. Resolve
        # against a fresh sample and bind its exact packed ordering to the
        # active workspace, capture and original manifest.
        manifest = (p / "manifest.json").read_bytes()
        if json.loads(manifest).get("state") != "complete":
            raise ValueError("Manual start requires complete captures")
        data = sample_capture(p)
        digest = hashlib.sha256()
        for part in (str(root).encode(), p.name.encode(), manifest, data):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
        return data, digest.hexdigest()

    @app.get("/api/scans/{name}/preview")
    def capture_preview(name: str, manual: bool = False):
        try:
            p = scan(name)
            if manual:
                data, token = manual_preview(p)
                return Response(data, media_type="application/octet-stream",
                                headers={"X-ScanMerge-Preview-Token": token, "Cache-Control": "no-store"})
            m = json.loads((p / "manifest.json").read_text())
            frames = frame_directories(p, m)
            key = (p.name, m.get("state"), len(frames))
            with lock:
                cached = preview_cache.get(key)
                if cached is not None:
                    preview_cache.move_to_end(key)
                    return Response(cached, media_type="application/octet-stream")
            data = sample_capture(p)
            with lock:
                preview_cache[key] = data
                if len(preview_cache) > 8:
                    preview_cache.popitem(last=False)
            return Response(data, media_type="application/octet-stream")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/scans/{name}/frames")
    def capture_frames(name: str):
        try:
            p = scan(name)
            m = json.loads((p / "manifest.json").read_text())
            out = []
            for idx, folder in enumerate(frame_directories(p, m)):
                meta = json.loads((folder / "frame.json").read_text())
                tags_path = folder / "apriltags.json"
                tags = []
                if tags_path.is_file() and not tags_path.is_symlink():
                    tags = sorted({int(d["id"]) for d in json.loads(tags_path.read_text()).get("detections", [])})
                out.append({
                    "index": idx,
                    "name": folder.name,
                    "timestamp_s": meta.get("timestamp_s"),
                    "has_depth": bool(meta.get("depth") and meta.get("confidence")),
                    "quality": meta.get("quality"),
                    "tags": tags,
                })
            return {"session_id": m.get("session_id"), "frames": out}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/scans/{name}/frames/{index}/rgb.jpg")
    def capture_frame_rgb(name: str, index: int):
        try:
            p = scan(name)
            m = json.loads((p / "manifest.json").read_text())
            frames = frame_directories(p, m)
            if not 0 <= index < len(frames):
                raise HTTPException(404, "Frame index out of range")
            rgb = frames[index] / "rgb.jpg"
            if rgb.is_symlink() or not rgb.is_file():
                raise HTTPException(404, "RGB frame missing")
            return FileResponse(rgb, media_type="image/jpeg")
        except HTTPException:
            raise
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/scans/{name}/frames/{index}/tags")
    def capture_frame_tags(name: str, index: int):
        try:
            p = scan(name)
            m = json.loads((p / "manifest.json").read_text())
            frames = frame_directories(p, m)
            if not 0 <= index < len(frames):
                raise HTTPException(404, "Frame index out of range")
            folder = frames[index]
            meta = json.loads((folder / "frame.json").read_text())
            tags_path = folder / "apriltags.json"
            detections = []
            if tags_path.is_file() and not tags_path.is_symlink():
                detections = json.loads(tags_path.read_text()).get("detections", [])
            return {
                "rgb_width": meta.get("rgb_width"),
                "rgb_height": meta.get("rgb_height"),
                "quality": meta.get("quality"),
                "detections": detections,
            }
        except HTTPException:
            raise
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/scans/{name}/calibration")
    def get_scan_calibration(name: str):
        try:
            cap = scan(name)
            cal = load_calibration(cap)
            return cal if cal is not None else {
                "schema_version": 1,
                "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
                "T_rgb_depth": np.eye(4).tolist(),
                "depth_scale": 1.0,
                "source": "nominal",
            }
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.put("/api/scans/{name}/calibration")
    def put_scan_calibration(name: str, payload: CalibrationInput):
        try:
            cap = scan(name)
            out = save_calibration(
                cap,
                payload.distortion,
                T_rgb_depth=payload.T_rgb_depth,
                device_model=payload.device_model,
                source=payload.source,
            )
            return {"ok": True, "path": str(out.relative_to(cap)), "profile": load_calibration(cap)}
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/results")
    def list_results():
        items = []
        for folder in output.iterdir():
            if not JOB_ID.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
                continue
            with lock:
                active_job = jobs.get(folder.name)
                if active_job and active_job["state"] in ("queued", "running"):
                    continue
            files = sorted(f.name for f in folder.iterdir() if f.is_file() and not f.is_symlink())
            clouds = [n for n in files if n in {"target.ply", "source-aligned.ply"} or re.fullmatch(r"cloud-\d{3}\.ply", n)]
            if not clouds and "network.json" not in files and "alignment.json" not in files:
                continue
            kind = "network" if "network.json" in files else "pairwise" if "alignment.json" in files else "other"
            ready = bool(clouds)
            if kind == "network":
                try:
                    ready = bool(json.loads((folder / "network.json").read_text()).get("ready_for_export"))
                except ValueError:
                    ready = False
            elif kind == "pairwise":
                ready = "alignment.json" in files
            items.append({
                "id": folder.name,
                "kind": kind,
                "ready_for_export": ready,
                "clouds": clouds,
                "files": files,
                "mtime": folder.stat().st_mtime,
            })
        items.sort(key=lambda r: r["mtime"], reverse=True)
        return items

    @app.get("/api/plans")
    def list_plans():
        return sorted(p.name for p in plans.glob("*.dxf") if p.is_file() and not p.is_symlink())

    @app.get("/api/plans/{name}")
    def plan(name: str, meters_per_unit: float | None = None):
        p = plans / name
        if Path(name).name != name or not name.endswith(".dxf") or p.is_symlink() or not p.is_file():
            raise HTTPException(404,"Unknown plan")
        try:
            data = read_plan(p, meters_per_unit)
            data["floor"] = p.stem
            return data
        except (ValueError, OverflowError, OSError) as exc:
            raise HTTPException(400,str(exc))
        except Exception as exc:
            raise HTTPException(400,"DXF import failed: "+str(exc))

    def _safe_plan_stem(raw_name: str, fallback: str) -> str:
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", (raw_name or fallback).strip()).strip("-.") or fallback
        if Path(stem).name != stem or stem.startswith("."):
            raise HTTPException(400, "Invalid floor plan name")
        return stem[:64]

    def _load_plan_source(name: str) -> dict:
        p = plans / name
        if Path(name).name != name or p.is_symlink() or not p.is_file():
            raise HTTPException(404, "Unknown floor plan source")
        raw = json.loads(p.read_text(encoding="utf-8"))
        if name.endswith(".roomplan.json"):
            return parse_roomplan(raw)
        if name.endswith(".plan.json"):
            return raw
        raise HTTPException(400, "Unsupported plan JSON format")

    def _write_plan_bundle(stem: str, plan_data: dict, *, include_objects_3d: bool = True) -> dict:
        if plans.is_symlink():
            raise HTTPException(409, "Invalid plans directory symlink")
        plans.mkdir(parents=True, exist_ok=True)
        out_files = {
            "json": f"{stem}.plan.json",
            "openplan3d": f"{stem}.openplan3d.json",
            "dxf": f"{stem}.dxf",
            "svg": f"{stem}.svg",
            "pdf": f"{stem}.pdf",
            "glb": f"{stem}.glb",
            "ply": f"{stem}.ply",
            "obj": f"{stem}.obj",
        }
        for fname in out_files.values():
            target = plans / fname
            if target.is_symlink():
                raise HTTPException(409, "Invalid target symlink in plans directory")
        (plans / out_files["json"]).write_text(json.dumps(plan_data, indent=2), encoding="utf-8")
        (plans / out_files["openplan3d"]).write_text(
            json.dumps(export_openplan3d_json(plan_data), indent=2), encoding="utf-8"
        )
        export_dxf(plan_data, plans / out_files["dxf"])
        export_svg(plan_data, plans / out_files["svg"])
        export_pdf(plan_data, plans / out_files["pdf"])
        export_glb(plan_data, plans / out_files["glb"], include_objects=include_objects_3d)
        export_ply(plan_data, plans / out_files["ply"], include_objects=include_objects_3d)
        export_obj(plan_data, plans / out_files["obj"], include_objects=include_objects_3d)
        return out_files

    def _resolve_texture_sources(plan_data: dict, reference_session: str, network_job: str | None):
        if network_job:
            if not JOB_ID.fullmatch(network_job):
                raise HTTPException(400, "Invalid alignment job ID")
            net = _load_alignment_as_network(network_job)
            caps = [scan(name) for name in net.get("T_reference_session", {})]
            if not caps:
                raise HTTPException(400, "Alignment job has no sessions")
            return caps, net
        sess_name = reference_session.strip() or str((plan_data.get("metadata") or {}).get("capture") or "").strip()
        if not sess_name:
            raise HTTPException(400, "Select a Ref scan (or Alignment job) with RGB+depth photos to texture 3D walls & furniture")
        return [scan(sess_name)], None

    def _run_wall_texturing(
        stem: str,
        plan_data: dict,
        *,
        scene_name: str,
        reference_session: str,
        network_job: str | None = None,
        include_objects_3d: bool = True,
        atlas_size: int = 1024,
        depth_tolerance_mm: float = 80.0,
        frame_step: int = 2,
        mask_tags: bool = True,
        tag_mask_mode: str | None = None,
        block_size: int = 256,
        harmonize: bool = True,
    ):
        raw_scene = (scene_name or f"{stem}-walls").strip()
        clean_scene = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw_scene).strip(".-") or f"{stem}-walls"
        clean_scene = clean_scene[:96]
        if not SCENE_NAME.fullmatch(clean_scene):
            raise HTTPException(400, "Invalid 3D wall scene name")
        captures, network = _resolve_texture_sources(plan_data, reference_session, network_job)
        res = texture_wall_scene(
            plan_data,
            captures,
            output_glb=plans / f"{stem}.glb",
            scene_dir=root / "scenes" / clean_scene,
            network=network,
            include_objects=include_objects_3d,
            atlas_size=atlas_size,
            depth_tolerance=depth_tolerance_mm / 1000.0,
            frame_step=frame_step,
            mask_tags=mask_tags,
            tag_mask_mode=tag_mask_mode,
            block_size=block_size,
            harmonize=harmonize,
            room=clean_scene,
        )
        return clean_scene, res

    def _publish_wall_scene(
        stem: str,
        plan_data: dict,
        scene_name: str,
        reference_session: str,
        *,
        include_objects_3d: bool = True,
    ) -> str | None:
        raw_scene = (scene_name or f"{stem}-walls").strip()
        clean_scene = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw_scene).strip(".-") or f"{stem}-walls"
        clean_scene = clean_scene[:96]
        if not SCENE_NAME.fullmatch(clean_scene):
            raise HTTPException(400, "Invalid 3D wall scene name")
        ref = reference_session.strip() or None
        if ref is not None:
            scan(ref)
        export_wall_scene(
            plan_data,
            root / "scenes" / clean_scene,
            reference_session=ref,
            room=clean_scene,
            include_objects=include_objects_3d,
        )
        return clean_scene

    def _load_plan_annotations(stem: str) -> list[dict]:
        ap = plans / f"{stem}.annotations.json"
        if ap.is_symlink() or not ap.is_file():
            return []
        try:
            data = json.loads(ap.read_text(encoding="utf-8"))
            items = data.get("items") if isinstance(data, dict) else []
            return items if isinstance(items, list) else []
        except (ValueError, OSError):
            return []

    @app.get("/api/floorplans")
    def list_floorplans():
        roomplans = sorted(
            p.name for p in plans.glob("*.roomplan.json") if p.is_file() and not p.is_symlink()
        )
        generated = []
        for p in sorted(plans.glob("*.plan.json")):
            if p.is_symlink() or not p.is_file():
                continue
            stem = p.name[:-len(".plan.json")]
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                metrics = data.get("metrics", {})
            except (ValueError, OSError):
                metrics = {}
            available = [
                kind for kind, ext in [
                    ("json", ".plan.json"),
                    ("openplan3d", ".openplan3d.json"),
                    ("dxf", ".dxf"),
                    ("svg", ".svg"),
                    ("pdf", ".pdf"),
                    ("glb", ".glb"),
                    ("ply", ".ply"),
                    ("obj", ".obj"),
                ]
                if (plans / f"{stem}{ext}").is_file() and not (plans / f"{stem}{ext}").is_symlink()
            ]
            scene_cand = f"{stem}-walls"
            scene_exists = (root / "scenes" / scene_cand / "scene.json").is_file()
            generated.append({
                "stem": stem,
                "files": available,
                "metrics": metrics,
                "scene_name": scene_cand if scene_exists else None,
                "annotation_count": len(_load_plan_annotations(stem)),
            })
        return {"roomplans": roomplans, "generated": generated}

    @app.post("/api/floorplans/generate")
    def generate_floorplan(req: FloorPlanGenerateRequest):
        try:
            if req.source_kind == "capture":
                cap = scan(req.source_name)
                raw_plan = extract_plan_from_capture(
                    cap,
                    voxel_size=req.voxel_size,
                    outlier_k=req.outlier_k,
                    detect_objects=req.detect_objects,
                )
                default_stem = cap.stem
                ref_sess = req.reference_session or req.source_name
            else:
                p = plans / req.source_name
                if Path(req.source_name).name != req.source_name or not req.source_name.endswith(".roomplan.json") or p.is_symlink() or not p.is_file():
                    raise HTTPException(404, "Unknown RoomPlan file")
                raw_plan = parse_roomplan(json.loads(p.read_text(encoding="utf-8")))
                default_stem = req.source_name[:-len(".roomplan.json")]
                ref_sess = req.reference_session

            if req.straighten:
                plan_data = straighten_plan(
                    raw_plan,
                    align_dominant=req.align_dominant,
                    ortho_snap_deg=req.ortho_snap_deg,
                    endpoint_snap_m=req.endpoint_snap_m,
                    merge_collinear=req.merge_collinear,
                    straighten_objects=req.straighten_objects,
                    object_snap_deg=req.object_snap_deg,
                    object_wall_snap_m=req.object_wall_snap_m,
                )
            elif req.straighten_objects:
                plan_data = straighten_furniture(
                    raw_plan,
                    object_snap_deg=req.object_snap_deg,
                    wall_snap_m=req.object_wall_snap_m,
                )
            else:
                plan_data = raw_plan
            stem = _safe_plan_stem(req.output_name, f"{default_stem}-plan")
            files_map = _write_plan_bundle(stem, plan_data, include_objects_3d=req.include_objects_3d)
            texture_stats = None
            if req.texture_photos:
                saved_scene, tex_res = _run_wall_texturing(
                    stem,
                    plan_data,
                    scene_name=req.scene_name,
                    reference_session=ref_sess,
                    network_job=req.network_job,
                    include_objects_3d=req.include_objects_3d,
                    atlas_size=req.atlas_size,
                )
                texture_stats = tex_res["stats"]
            else:
                saved_scene = (
                    _publish_wall_scene(stem, plan_data, req.scene_name, ref_sess, include_objects_3d=req.include_objects_3d)
                    if req.save_scene
                    else None
                )
            return {"stem": stem, "plan": plan_data, "files": files_map, "scene_name": saved_scene, "texture_stats": texture_stats}
        except HTTPException:
            raise
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/floorplans/stitch")
    def stitch_floorplans(req: FloorPlanStitchRequest):
        try:
            target_data = _load_plan_source(req.target_plan)
            moving_data = _load_plan_source(req.moving_plan)
            tdoor, mdoor = req.target_door_id, req.moving_door_id
            if not tdoor or not mdoor:
                pair = suggest_door_pair(target_data, moving_data)
                if pair is None:
                    raise ValueError("Both plans must contain at least one door for automatic stitching")
                tdoor = tdoor or pair[0]
                mdoor = mdoor or pair[1]
            stitched = align_rooms_by_door(target_data, moving_data, tdoor, mdoor)
            if req.straighten:
                stitched = straighten_plan(
                    stitched,
                    ortho_snap_deg=req.ortho_snap_deg,
                    straighten_objects=req.straighten_objects,
                    object_snap_deg=req.object_snap_deg,
                    object_wall_snap_m=req.object_wall_snap_m,
                )
            elif req.straighten_objects:
                stitched = straighten_furniture(
                    stitched,
                    object_snap_deg=req.object_snap_deg,
                    wall_snap_m=req.object_wall_snap_m,
                )
            stem = _safe_plan_stem(req.output_name, "stitched-floorplan")
            files_map = _write_plan_bundle(stem, stitched, include_objects_3d=req.include_objects_3d)
            saved_scene = (
                _publish_wall_scene(
                    stem,
                    stitched,
                    req.scene_name,
                    req.reference_session,
                    include_objects_3d=req.include_objects_3d,
                )
                if req.save_scene
                else None
            )
            return {"stem": stem, "plan": stitched, "files": files_map, "scene_name": saved_scene}
        except HTTPException:
            raise
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/floorplans/{stem}/straighten-objects")
    def straighten_plan_objects(stem: str, req: StraightenObjectsRequest):
        try:
            safe = _safe_plan_stem(stem, "plan")
            p = plans / f"{safe}.plan.json"
            if p.is_symlink() or not p.is_file():
                raise HTTPException(404, "Unknown generated floor plan")
            current = json.loads(p.read_text(encoding="utf-8"))
            updated = straighten_furniture(
                current,
                object_snap_deg=req.object_snap_deg,
                wall_snap_m=req.object_wall_snap_m,
            )
            files_map = _write_plan_bundle(safe, updated, include_objects_3d=req.include_objects_3d)
            ref_sess = req.reference_session or (current.get("metadata") or {}).get("capture", "")
            saved_scene = (
                _publish_wall_scene(
                    safe,
                    updated,
                    req.scene_name,
                    ref_sess,
                    include_objects_3d=req.include_objects_3d,
                )
                if req.save_scene
                else None
            )
            return {"stem": safe, "plan": updated, "files": files_map, "scene_name": saved_scene}
        except HTTPException:
            raise
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/floorplans/{stem}/texture")
    def texture_plan_walls(stem: str, req: TextureFloorPlanRequest):
        try:
            safe = _safe_plan_stem(stem, "plan")
            p = plans / f"{safe}.plan.json"
            if p.is_symlink() or not p.is_file():
                raise HTTPException(404, "Unknown generated floor plan")
            plan_data = json.loads(p.read_text(encoding="utf-8"))
            clean_scene, res = _run_wall_texturing(
                safe,
                plan_data,
                scene_name=req.scene_name,
                reference_session=req.reference_session,
                network_job=req.network_job,
                include_objects_3d=req.include_objects_3d,
                atlas_size=req.atlas_size,
                depth_tolerance_mm=req.depth_tolerance_mm,
                frame_step=req.frame_step,
                mask_tags=req.mask_tags,
                tag_mask_mode=req.tag_mask_mode,
                block_size=req.block_size,
                harmonize=req.harmonize,
            )
            return {"stem": safe, "scene_name": clean_scene, **res}
        except HTTPException:
            raise
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/floorplans/{stem}/plan")
    def get_floorplan(stem: str):
        safe = _safe_plan_stem(stem, "plan")
        p = plans / f"{safe}.plan.json"
        if p.is_symlink() or not p.is_file():
            raise HTTPException(404, "Unknown generated floor plan")
        data = json.loads(p.read_text(encoding="utf-8"))
        data["annotations"] = _load_plan_annotations(safe)
        return data

    @app.delete("/api/floorplans/{stem}/annotations/{ann_id}")
    def delete_floorplan_annotation(stem: str, ann_id: str):
        safe = _safe_plan_stem(stem, "plan")
        ap = plans / f"{safe}.annotations.json"
        if ap.is_symlink() or not ap.is_file():
            raise HTTPException(404, "Annotations file not found")
        items = _load_plan_annotations(safe)
        kept = [a for a in items if str(a.get("id")) != ann_id]
        if len(kept) == len(items):
            raise HTTPException(404, "Annotation not found")
        tmp = plans / f".ann-{uuid4().hex}.tmp"
        try:
            tmp.write_text(json.dumps({"schema_version": 1, "plan": f"{safe}.plan.json", "units": "m", "items": kept}, indent=2), encoding="utf-8")
            tmp.replace(ap)
        finally:
            tmp.unlink(missing_ok=True)
        return {"deleted": ann_id, "remaining": len(kept)}

    @app.get("/api/floorplans/{stem}/file/{kind}")
    def download_floorplan_file(stem: str, kind: Literal["dxf", "svg", "pdf", "json", "openplan3d", "glb", "ply", "obj"]):
        safe = _safe_plan_stem(stem, "plan")
        ext_map = {
            "dxf": ".dxf",
            "svg": ".svg",
            "pdf": ".pdf",
            "json": ".plan.json",
            "openplan3d": ".openplan3d.json",
            "glb": ".glb",
            "ply": ".ply",
            "obj": ".obj",
        }
        fname = f"{safe}{ext_map[kind]}"
        p = plans / fname
        if p.is_symlink() or not p.is_file():
            raise HTTPException(404, "Requested export file not found")
        return FileResponse(p, filename=fname)

    @app.get("/api/jobs/{job}/preview/{name}")
    def preview(job: str, name: str):
        if name not in {"target.ply","source-aligned.ply"} and not re.fullmatch(r"cloud-\d{3}\.ply",name):
            raise HTTPException(404)
        folder = _completed_job_dir(job)
        p = folder / name
        if not p.is_file() or p.is_symlink():
            raise HTTPException(404)
        try:
            return Response(sample_ply(p),media_type="application/octet-stream")
        except (ValueError,OSError) as exc:
            raise HTTPException(400,str(exc))

    @app.get("/api/assets")
    def assets():
        return list_assets(root)

    @app.get("/api/capabilities")
    def capabilities():
        mc = metal_capability()
        return {
            "metal_tsdf": mc["available"],
            "metal_device": mc.get("device"),
            "object_capture": bool(worker and worker.is_file()),
            "texturing": evaluate_metal_texturing(),
        }

    @app.get("/api/transfer/status")
    def transfer_status():
        import socket
        meta_path = Path.home() / ".scanmerge3d" / "transfer.json"
        info = {}
        if meta_path.is_file():
            try:
                info = json.loads(meta_path.read_text())
            except (OSError, json.JSONDecodeError):
                info = {}
        port = int(info.get("port") or 8766)
        running = False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                running = True
        except OSError:
            running = False
        return {
            "running": running,
            "port": port,
            "endpoint": info.get("endpoint"),
            "fallback_endpoint": info.get("fallback_endpoint"),
            "hostname": info.get("hostname"),
            "ips": info.get("ips") or [],
        }

    @app.post("/api/assets/publish")
    def api_publish_asset(spec: PublishAssetRequest):
        import tempfile
        try:
            if spec.asset_job:
                if not JOB_ID.fullmatch(spec.asset_job):
                    raise ValueError("Invalid asset job ID")
                asset_file = output / spec.asset_job / "model.usdz"
            elif spec.asset_path:
                cand = (root / spec.asset_path).resolve()
                if cand != root and root not in cand.parents:
                    raise ValueError("Asset path must stay inside workspace")
                asset_file = cand
            else:
                raise ValueError("Specify asset_job or asset_path")
            if not asset_file.is_file() or asset_file.is_symlink():
                raise ValueError("Asset file not found")
            with tempfile.NamedTemporaryFile("w", suffix=".json", dir=root / "objects" if (root / "objects").exists() else root) as tf:
                json.dump({
                    "object_id": spec.object_id,
                    "reference_session": spec.reference_session,
                    "controls": spec.controls,
                    "checkpoints": spec.checkpoints,
                }, tf)
                tf.flush()
                meta = publish_asset(
                    root, asset_file, Path(tf.name), spec.review_note,
                    threshold_m=spec.threshold_mm / 1000.0, metric=spec.metric,
                )
            return meta
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/compose")
    def api_compose_scene(req: ComposeSceneRequest):
        try:
            if not SCENE_NAME.fullmatch(req.base_scene) or not SCENE_NAME.fullmatch(req.scene_name):
                raise ValueError("Invalid base or output scene name")
            base_dir = root / "scenes" / req.base_scene
            out_dir = root / "scenes" / req.scene_name
            if not (base_dir / "scene.json").is_file():
                raise ValueError("Base scene not found")
            if out_dir.exists():
                raise ValueError("Output scene name already exists")
            res = compose_streaming_scene(
                root,
                base_dir,
                {"review_note": req.review_note, "objects": [o.model_dump() for o in req.objects]},
                out_dir,
            )
            return {
                "scene_name": req.scene_name,
                "tiles": len(res["tiles"]),
                "objects": len(res["objects"]),
                "removed_triangles_by_object": res["removed_triangles_by_object"],
            }
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/photos")
    def list_photos():
        return {"worker_configured": bool(worker and worker.is_file()),
                "folders": sorted(p.name for p in photos.iterdir()
                                  if p.is_dir() and not p.is_symlink() and not p.name.startswith("."))}

    @app.get('/api/object-inputs')
    def object_inputs():
        try:
            inputs, warnings = object_take.catalog(root)
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return dict(workspace=str(root), inputs=inputs, warnings=warnings, minimum=object_take.MIN_IMAGES,
                    worker_configured=bool(worker and find_objectcapture_worker(worker)))

    def photo_input(spec, verify=False):
        object_take.directory(output)
        if spec.workspace is not None and spec.workspace != str(root):
            raise ValueError('Active Studio workspace changed. Refresh object inputs.')
        if spec.kind == 'take':
            image_dir, count = object_take.take_input(root, spec.folder, verify=verify)
        else:
            if not spec.folder or Path(spec.folder).name != spec.folder or spec.folder.startswith('.'):
                raise ValueError('Invalid photo folder')
            image_dir = object_take.directory(photos) / spec.folder
            count = object_take.legacy_images(image_dir)
        if count < object_take.MIN_IMAGES:
            raise ValueError(f'At least {object_take.MIN_IMAGES} images required ({count} available)')
        return image_dir

    def run_photo(job, spec):
        folder = output / job
        try:
            update(job,state="running",stage="Apple Object Capture",progress=0)
            object_take.directory(folder)
            update(job, stage="Verifying photo input")
            image_dir = photo_input(spec, verify=True)
            update(job, stage="Apple Object Capture")
            log_path = folder / "objectcapture.jsonl"
            finished = False
            with log_path.open("x") as log, subprocess.Popen(
                [str(worker), str(image_dir), str(folder/"model.usdz"), spec.detail],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", bufsize=1
            ) as process:
                _register_process(job, process)
                try:
                    for line in process.stdout:
                        evs = job_events.get(job)
                        if evs is not None and (evs["cancel"].is_set() or evs.get("kill", evs["cancel"]).is_set()):
                            process.terminate()
                            raise JobCancelledError("Cancelled by operator")
                        log.write(line); log.flush()
                        try:
                            event = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(event,dict):
                            continue
                        if event.get("event") == "progress":
                            update(job,progress=event.get("fraction"))
                        elif event.get("event") == "finished":
                            finished = True
                        elif event.get("event") in ("invalidSample","skippedSample","automaticDownsampling"):
                            update(job,last_warning=event)
                        elif event.get("event") == "error":
                            update(job,worker_error=event.get("message"))
                    code = process.wait()
                finally:
                    _unregister_process(job, process)
            _check_job_control(job)
            model = folder / "model.usdz"
            if code != 0 or not finished or model.is_symlink() or not model.is_file() or model.stat().st_size == 0:
                raise RuntimeError(f"Object Capture did not complete (exit {code}); inspect local log")
            update(job,state="complete",stage="Model generated; placement not validated",
                   progress=1,model_path=str(model),files=["model.usdz","objectcapture.jsonl"])
        except JobCancelledError as e:
            update(job,state="cancelled",stage="Cancelled",error=str(e),files=["objectcapture.jsonl"])
        except Exception as e:
            update(job,state="failed",stage="Stopped",error=str(e),files=["objectcapture.jsonl"])

    @app.post("/api/photos/reconstruct")
    def submit_photo(spec: PhotoRequest):
        if not worker or not worker.is_file():
            raise HTTPException(503,"Build and configure the native Object Capture worker first")
        if spec.detail not in ("preview","medium","full","raw"):
            raise HTTPException(400,"Unsupported detail")
        try:
            photo_input(spec)
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc
        if not find_objectcapture_worker(worker):
            raise HTTPException(503, 'Object Capture worker is not executable')
        with lock:
            if any(j["state"] in ("queued","running") for j in jobs.values()):
                raise HTTPException(409,"A reconstruction is already active")
            job=uuid4().hex
            (output/job).mkdir()
            _sync_create_job(job, kind="objectcapture", files=[],
                             folder=spec.folder, kind_spec=spec.kind, detail=spec.detail)
        executor.submit(run_photo,job,spec)
        return {"id":job}

    def _scan_catalog(include_tags):
        result = []
        for p in sorted(scans.glob("*.scanmerge")):
            try:
                p = scan(p.name)
                m = json.loads((p / "manifest.json").read_text())
                frames = frame_directories(p, m)
                tags = set()
                has_depth = False
                for f in frames:
                    if include_tags:
                        ap = f / "apriltags.json"
                        if ap.is_file() and not ap.is_symlink():
                            for d in json.loads(ap.read_text()).get("detections", []):
                                tags.add(int(d["id"]))
                    elif has_depth:
                        break
                    if not has_depth:
                        meta = json.loads((f / "frame.json").read_text())
                        has_depth = bool(meta.get("depth") and meta.get("confidence"))
                entry = {"name":p.name,"label":m.get("label"),"frames":len(frames),
                         "state":m.get("state"),"lidar":m.get("lidar_enabled"),
                         "has_depth":has_depth,"tags":sorted(tags)}
                if m.get("capture_settings") is not None:
                    try:
                        entry["effective_configuration"] = validate_capture_settings(m["capture_settings"])
                    except ValueError as exc:
                        entry["configuration_warning"] = str(exc)
                result.append(entry)
            except (ValueError, OSError, TypeError) as e:
                result.append({"name":p.name,"error":str(e)})
        return result

    @app.get("/api/scans")
    def list_scans():
        return _scan_catalog(include_tags=True)

    @app.get("/api/merge")
    def merge_catalog():
        return {"workspace": str(root), "captures": [item for item in _scan_catalog(include_tags=False)
                if item.get("state") == "complete" and item.get("has_depth")]}

    def update(job, **values):
        with lock:
            cur = jobs.get(job) or job_store.get_job(job)
            evs = job_events.get(job)
            if cur is not None and cur.get("state") == "cancelled" and values.get("state") != "queued":
                if evs is not None and (evs["cancel"].is_set() or evs.get("kill", evs["cancel"]).is_set()):
                    return
            updated = job_store.update_job(job, **values)
            if job in jobs:
                jobs[job].update(values)
                if updated is not None:
                    jobs[job] = updated
            elif updated is not None:
                jobs[job] = updated

    def _assisted_align(source_cap, target_cap, source_tags, target_tags):
        shared = sorted(set(source_tags) & set(target_tags))
        if not shared:
            raise ValueError("No shared AprilTags found between these sessions")
        vs = sample_capture_vertices(source_cap, limit=35000)
        vt = sample_capture_vertices(target_cap, limit=35000)
        ps = np.column_stack([vs["x"], vs["y"], vs["z"]]).astype(float)
        pt = np.column_stack([vt["x"], vt["y"], vt["z"]]).astype(float)
        cs = np.column_stack([vs["red"], vs["green"], vs["blue"]])
        ct = np.column_stack([vt["red"], vt["green"], vt["blue"]])
        candidates = []
        if len(shared) >= 2:
            try:
                pair_fit = align_tags(source_tags, target_tags, threshold_m=0.05, min_inliers=2)
                candidates.append((pair_fit["inlier_ids"], np.asarray(pair_fit["T_target_source"], float)))
            except (ValueError, np.linalg.LinAlgError):
                pass
        for k in shared:
            candidates.append(([k], rigid_fit(np.asarray(source_tags[k], float),
                                              np.asarray(target_tags[k], float))))
        best = None
        last_reason = "no improvement"
        for used_tags, T0 in candidates:
            # Evaluate both directions so an asymmetric small-vs-large cloud pair still matches on the smaller cloud's overlap.
            for reverse, (src_pts, tgt_pts, sc, tc, T_init) in (
                (False, (ps, pt, cs, ct, T0)),
                (True, (pt, ps, ct, cs, np.linalg.inv(T0))),
            ):
                try:
                    icp = refine(transform_points(T_init, src_pts), tgt_pts, max_distance=0.12,
                                 max_iterations=100, max_shift=0.20,
                                 max_rotation_deg=8.0, min_overlap=0.20,
                                 src_colors=sc, tgt_colors=tc)
                except ValueError as exc:
                    last_reason = str(exc)
                    continue
                if not icp["candidate_ok"]:
                    last_reason = icp.get("reason") or ("did not converge" if not icp["converged"] else "no improvement")
                    continue
                T_cand = np.asarray(icp["T_refined_reference_reference"], float) @ T_init
                if reverse:
                    T_cand = np.linalg.inv(T_cand)
                score = (len(used_tags), icp["final_overlap"], -icp["final_clipped_rmse_m"])
                if best is None or score > best[0]:
                    best = (score, used_tags, T_cand, icp)
        if best is None:
            raise ValueError(f"Assisted tag+ICP alignment rejected ({last_reason})")
        _, used_tags, T_final, icp = best
        tag_rmse = {}
        for k in shared:
            ak = np.asarray(source_tags[k], float)
            bk = np.asarray(target_tags[k], float)
            tag_rmse[k] = float(np.sqrt(np.mean(np.sum((transform_points(T_final, ak) - bk) ** 2, axis=1))))
        if min(tag_rmse.values()) > 0.15:
            raise ValueError("Assisted ICP drifted beyond 150 mm from shared marker")
        return {
            "mode": "assisted_tag_plus_icp",
            "warning": "Aligned using assisted tag+ICP fallback; not a surveyed multi-tag registration.",
            "T_target_source": T_final.tolist(),
            "inlier_ids": used_tags,
            "rejected_ids": [k for k in shared if k not in used_tags],
            "tag_rmse_m": tag_rmse,
            "inlier_rmse_m": float(np.sqrt(np.mean(np.square([tag_rmse[k] for k in used_tags])))),
            "icp": icp,
        }

    extract_cache_dir = output / ".extract-cache"
    extract_cache_dir.mkdir(exist_ok=True)

    def extract_cached(capture_path, registry):
        manifest = json.loads((capture_path / "manifest.json").read_text())
        frames = frame_directories(capture_path, manifest)
        cal = load_calibration(capture_path)
        sizes_sig = sorted((int(m["tag_id"]), m.get("measured_size_m"), bool(m.get("is_checkpoint", False))) for m in registry["markers"])
        key_payload = json.dumps({
            "v": 4,
            "name": capture_path.name,
            "session_id": manifest.get("session_id"),
            "state": manifest.get("state"),
            "frames": len(frames),
            "sizes": sizes_sig,
            "cal": cal,
        }, sort_keys=True)
        digest = hashlib.sha256(key_payload.encode()).hexdigest()[:24]
        cache_file = extract_cache_dir / f"{digest}.json"
        if cache_file.is_file() and not cache_file.is_symlink():
            try:
                return json.loads(cache_file.read_text())
            except ValueError:
                pass
        data = extract(capture_path, registry)
        temp = extract_cache_dir / f".{digest}-{uuid4().hex}"
        try:
            temp.write_text(json.dumps(data, indent=2, allow_nan=False))
            temp.replace(cache_file)
        finally:
            temp.unlink(missing_ok=True)
        return data

    def _compute_pairwise(folder, job, source_name, target_name, allow_assisted=False, use_icp=False,
                          strict_merge=False):
        a, b = scan(source_name), scan(target_name)
        registry = load_registry()
        update(job, stage=f"Extracting AprilTags: {source_name}")
        source = extract_cached(a, registry)
        update(job, stage=f"Extracting AprilTags: {target_name}")
        target = extract_cached(b, registry)
        for name, result in [("source.json", source), ("target.json", target)]:
            (folder / name).write_text(json.dumps(result, indent=2, allow_nan=False))
        update(job, stage="Registering scans")
        shared = sorted(set(source["corners"]) & set(target["corners"]))
        alignment = None
        if len(shared) >= 3:
            try:
                alignment = align_tags(source["corners"], target["corners"])
                alignment["mode"] = "apriltag_se3"
                if strict_merge and alignment["rejected_ids"]:
                    raise ValueError(f"Conflicting shared AprilTags: {alignment['rejected_ids']}")
                if use_icp:
                    update(job, stage="Refining with conservative ICP")
                    vs = sample_capture_vertices(a, limit=35000)
                    vt = sample_capture_vertices(b, limit=35000)
                    ps = transform_points(np.asarray(alignment["T_target_source"]),
                                          np.column_stack([vs["x"], vs["y"], vs["z"]]).astype(float))
                    pt = np.column_stack([vt["x"], vt["y"], vt["z"]]).astype(float)
                    cs = np.column_stack([vs["red"], vs["green"], vs["blue"]])
                    ct = np.column_stack([vt["red"], vt["green"], vt["blue"]])
                    try:
                        candidate = refine(ps, pt, max_iterations=80, src_colors=cs, tgt_colors=ct)
                    except ValueError as exc:
                        if not strict_merge or str(exc) not in {
                            "Need at least 30 finite points per cloud", "Insufficient overlap",
                        }:
                            raise
                        icp = {"candidate_ok": False, "reason": str(exc)}
                    else:
                        icp = check_tags(candidate, source["corners"], target["corners"],
                                         alignment["T_target_source"])
                    alignment["icp"] = icp
                    if icp["candidate_ok"]:
                        alignment["T_target_source"] = icp["T_proposed_target_source"]
                        alignment["mode"] = "apriltag_se3_plus_icp"
            except ValueError:
                if not allow_assisted:
                    raise
        if alignment is None:
            if allow_assisted and shared:
                update(job, stage=f"Assisted alignment ({len(shared)} shared tag(s) + ICP)")
                alignment = _assisted_align(a, b, source["corners"], target["corners"])
            else:
                alignment = align_tags(source["corners"], target["corners"])
        alignment["source"] = source_name
        alignment["target"] = target_name
        (folder / "alignment.json").write_text(json.dumps(alignment, indent=2))
        return a, b, alignment

    def run(job, pair):
        folder = output / job
        try:
            _check_job_control(job)
            if pair.mode == "geometry":
                a, b = scan(pair.source), scan(pair.target)
                update(job, state="running", stage="Sampling LiDAR geometry", progress=0.15)
                alignment, provenance = _compute_geometry_pair(
                    job, pair.source, pair.target, manual_start=pair.manual_start)
                alignment = {
                    **alignment,
                    **provenance,
                    "source": pair.source,
                    "target": pair.target,
                    "mode": "geometry",
                    "warning": "Aligned using marker-free geometry; no AprilTag survey control.",
                }
                (folder / "alignment.json").write_text(json.dumps(alignment, indent=2, allow_nan=False))
                files = ["target.ply", "source-aligned.ply", "alignment.json"]
            else:
                update(job, state="running", stage="Extracting AprilTags", progress=0.15)
                a, b, alignment = _compute_pairwise(
                    folder, job, pair.source, pair.target,
                    allow_assisted=pair.allow_assisted, use_icp=pair.use_icp)
                files = ["target.ply", "source-aligned.ply", "alignment.json", "source.json", "target.json"]
            _check_job_control(job)
            update(job, stage="Exporting point clouds", progress=0.75)
            reports = {}
            for idx, (name,p,T) in enumerate([("target",b,None),("source-aligned",a,alignment["T_target_source"])]):
                _check_job_control(job)
                reports[name] = export_capture(p,folder/(name+".ply"),stride=4,alignment=T)
                update(job, progress=round(0.75 + 0.2 * (idx + 1) / 2, 3))
            update(job,state="complete",stage="Finished",progress=1.0,alignment=alignment,reports=reports,files=files)
        except JobCancelledError as e:
            update(job,state="cancelled",stage="Cancelled",error=str(e))
        except Exception as e:
            update(job,state="failed",stage="Stopped",error=str(e))

    @app.post("/api/jobs")
    def submit(pair: Pair):
        try:
            scan(pair.source); scan(pair.target)
            if pair.source == pair.target:
                raise ValueError("Select distinct sessions")
            if pair.mode == "apriltag":
                if pair.manual_start is not None:
                    raise ValueError("Manual preview start applies only to geometry-only mode")
                if not registry_db.as_capture_registry()["markers"] and not (root/"measured-markers.json").is_file():
                    raise ValueError("Missing measured-markers.json in workspace")
            elif pair.manual_start is not None:
                if pair.manual_start.moving.capture != pair.source or pair.manual_start.reference.capture != pair.target:
                    raise ValueError("Manual preview captures must match the selected source and target sessions")
        except ValueError as e:
            raise HTTPException(400,str(e))
        with lock:
            if any(j["state"] in ("queued","running") for j in jobs.values()):
                raise HTTPException(409,"A reconstruction is already active")
            job = uuid4().hex
            (output/job).mkdir()
            _sync_create_job(job, kind="pairwise")
        executor.submit(run,job,pair)
        return {"id":job}

    @app.get("/api/markers")
    def list_markers():
        return registry_db.list()

    @app.put("/api/markers/{tag_id}")
    def save_marker(tag_id: int, marker: MarkerInput):
        if tag_id != marker.tag_id:
            raise HTTPException(400,"Marker ID mismatch")
        try:
            registry_db.save(**marker.model_dump())
        except ValueError as e:
            raise HTTPException(400,str(e))
        return {"ok":True}

    def _connect_remaining(job, poses, remaining, observations, allow_assisted):
        assisted_edges = []
        while remaining:
            best_link = None
            for target_s in list(poses):
                for source_s in list(remaining):
                    shared = sorted(set(observations[source_s]) & set(observations[target_s]))
                    if not shared:
                        continue
                    # If >=3 tags are shared, try rigid tag consensus against this placed neighbor first.
                    if len(shared) >= 3:
                        try:
                            fit = align_tags(observations[source_s], observations[target_s])
                            score = (1, len(fit["inlier_ids"]), -fit["inlier_rmse_m"])
                            al = {
                                "T_target_source": fit["T_target_source"],
                                "icp": {"final_overlap": 1.0, "final_clipped_rmse_m": fit["inlier_rmse_m"]},
                            }
                            if best_link is None or score > best_link[0]:
                                best_link = (score, source_s, target_s, fit["inlier_ids"], al)
                            continue
                        except ValueError:
                            pass
                    if not allow_assisted:
                        continue
                    try:
                        update(job, stage=f"Testing link {source_s[:8]} -> {target_s[:8]} ({len(shared)} tag(s))")
                        al = _assisted_align(scan(source_s), scan(target_s),
                                             observations[source_s], observations[target_s])
                        score = (0, len(shared), al["icp"]["final_overlap"], -al["icp"]["final_clipped_rmse_m"])
                        if best_link is None or score > best_link[0]:
                            best_link = (score, source_s, target_s, shared, al)
                    except ValueError:
                        continue
            if best_link is None:
                break
            _, source_s, target_s, shared, al = best_link
            poses[source_s] = poses[target_s] @ np.asarray(al["T_target_source"], float)
            assisted_edges.append({
                "source": source_s, "target": target_s,
                "tags": shared, "icp_overlap": al["icp"]["final_overlap"],
                "icp_rmse_m": al["icp"]["final_clipped_rmse_m"],
            })
            remaining.remove(source_s)
        return assisted_edges

    def _compute_network(folder, job, sessions, reference, allow_assisted=False, bundle_adjust=True,
                         strict_merge=False, checkpoints=(), ba_level="session", adaptive_submaps=False,
                         frames_per_submap=25, interpolate_submaps=False):
        registry = load_registry()
        observations, extracted = {}, {}
        for i, name in enumerate(sessions):
            update(job, stage=f"Extracting {i+1}/{len(sessions)}: {name}")
            data = extract_cached(scan(name), registry)
            extracted[name] = data
            observations[name] = data["corners"]
            (folder / f"session-{i:03d}.json").write_text(json.dumps(data, indent=2, allow_nan=False))
        def _strict_conflicts(net):
            c = [[e["a"], e["b"]] for e in net["rejected_pairs"]]
            for e in net["edges"]:
                shared = set(observations[e["a"]]) & set(observations[e["b"]])
                if shared != set(e["inlier_tags"]):
                    c.append([e["a"], e["b"]])
            return c

        update(job, stage="Optimizing session network")
        network = register_network(observations, reference)
        conflicts = _strict_conflicts(network) if strict_merge else []
        if (not network["ready_for_export"] or conflicts) and (bundle_adjust or allow_assisted):
            for drift_thr in (0.045, 0.08):
                cand_net = register_network(observations, reference, threshold_m=drift_thr)
                cand_conflicts = _strict_conflicts(cand_net) if strict_merge else []
                if cand_net["ready_for_export"] and not cand_net["rejected_pairs"] and not cand_conflicts:
                    cand_net["drift_relaxed_threshold_m"] = drift_thr
                    network = cand_net
                    conflicts = []
                    break
        if strict_merge:
            # Do not silently drop a conflicting direct tag link (or a competing
            # consensus) even if an alternate path can connect the same captures.
            network["merge_conflicting_links"] = conflicts
            if conflicts:
                network["ready_for_export"] = False
        if not network["ready_for_export"] and allow_assisted:
            poses = {s: np.asarray(T, float) for s, T in network["T_reference_session"].items()}
            remaining = [s for s in sessions if s not in poses]
            assisted_edges = _connect_remaining(job, poses, remaining, observations, allow_assisted=True)
            if not remaining:
                network["T_reference_session"] = {s: T.tolist() for s, T in poses.items()}
                network["disconnected"] = []
                network["assisted_edges"] = assisted_edges
                network["mode"] = "assisted_network_with_icp"
                network["warning"] = "Network includes 1-2 tag + ICP links; not a surveyed multi-tag network."
                network["ready_for_export"] = True
        if network["ready_for_export"] and bundle_adjust:
            update(job, stage="Checking submap refinement" if strict_merge else
                   f"Running {ba_level}-level submap pose-graph & bundle adjustment")
            s_paths = {s: scan(s) for s in network["T_reference_session"]}
            s_poses = {s: np.asarray(T, float) for s, T in network["T_reference_session"].items()}
            if ba_level in ("room", "floor", "building"):
                hier_meta = {}
                reg_rows = registry_db.list()
                for s in s_paths:
                    m_info = json.loads((s_paths[s] / "manifest.json").read_text())
                    tags = set(extracted.get(s, {}).get("corners", {}).keys())
                    match_m = next((r for r in reg_rows if str(r["tag_id"]) in tags and (r.get("room") or r.get("floor"))), None)
                    hier_meta[s] = {
                        "room": (match_m or {}).get("room") or m_info.get("label") or s,
                        "floor": (match_m or {}).get("floor") or "default_floor",
                        "building": "default_building",
                    }
                ba = hierarchical_optimize_submaps(
                    s_paths, s_poses, registry, reference,
                    level=ba_level, hierarchy_metadata=hier_meta,
                    frames_per_submap=frames_per_submap, adaptive_partition=adaptive_submaps,
                )
            else:
                ba = optimize_submaps(
                    s_paths, s_poses, registry, reference,
                    frames_per_submap=frames_per_submap, adaptive_partition=adaptive_submaps,
                    level=ba_level,
                )
            if interpolate_submaps:
                network["interpolate_submaps"] = True
            if not apply_submap_proposal(network, ba, checkpoints=checkpoints):
                reason = network["submap_validation"].get("reason") or "Submap refinement rejected"
                if strict_merge:
                    network["merge_refinement_warning"] = (
                        f"Submap refinement was not supported or did not pass its checks ({reason}); kept the rigid tag network."
                    )
                else:
                    network["refinement_warning"] = (
                        f"Submap refinement rejected ({reason}); kept the rigid tag network."
                    )
        def _attach_connectivity_graph(net, extracted_map):
            graph = build_connectivity_graph(extracted_map, registry, network=net)
            net["marker_connectivity"] = graph
            net["independent_validation"] = graph["independent_validation"]
            return net

        if not network["ready_for_export"]:
            summary = "; ".join(
                f"{s[:8]} accepted={sorted(extracted[s]['corners'].keys())}"
                + (f" rejected={list(extracted[s]['rejected_tags'].items())[:3]}" if extracted[s]["rejected_tags"] else "")
                for s in sessions
            )
            network["diagnostic_summary"] = summary
        _attach_connectivity_graph(network, extracted)
        (folder / "network.json").write_text(json.dumps(network, indent=2, allow_nan=False))
        return network

    def resolve_manual_marks(selection):
        data, token = manual_preview(scan(selection.capture))
        if token != selection.preview_token:
            raise ValueError(f"Manual preview changed for {selection.capture}; reopen the picker and reselect pairs")
        points = np.frombuffer(data, dtype=VERTEX)
        if max(selection.indices) >= len(points):
            raise ValueError(f"Manual point index is outside the preview for {selection.capture}")
        records = points[selection.indices]
        xyz = np.column_stack([records[axis] for axis in "xyz"]).astype(np.float64)
        if not np.isfinite(xyz).all():
            raise ValueError(f"Manual preview contains non-finite points in {selection.capture}")
        return xyz

    def _compute_geometry_pair(job, moving, reference, manual_start=None, report_path=None):
        provenance = {"source": moving, "reference": reference}
        try:
            manual_marks = None
            if manual_start is not None:
                provenance["manual_preview_selection"] = manual_start.model_dump()
                update(job, stage="Checking manual preview pairs")
                manual_marks = (resolve_manual_marks(manual_start.moving),
                                resolve_manual_marks(manual_start.reference))
                provenance["manual_points_m"] = {"moving": manual_marks[0].tolist(),
                                                 "reference": manual_marks[1].tolist()}
            samples, sampling, errors = [], {}, []
            provenance["sampling"] = sampling
            for role, name in (("moving", moving), ("reference", reference)):
                stats = sampling[role] = {"capture": name}
                try:
                    samples.append(sample_session(scan(name), stats=stats))
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    stats["reason"] = str(exc)
                    errors.append(f"{role} ({name}): {exc}")
            if errors:
                raise ValueError("; ".join(errors))
            update(job, stage="Registering and checking overlapping surfaces")
            alignment = register_geometry(*samples, manual_marks=manual_marks, sampling=sampling)
            return alignment, provenance
        except (ValueError, KeyError, TypeError, OSError) as exc:
            if report_path is not None:
                report = exc.report if isinstance(exc, GeometryRejected) else {"accepted": False, "reason": str(exc)}
                report_path.write_text(json.dumps({**report, **provenance}, indent=2, allow_nan=False))
            raise

    def run_merge(job, spec):
        # Isolate these results from legacy saved-network discovery and extension.
        folder = output / job / "merge"
        notices = []
        try:
            update(job, state="running", stage="Sampling LiDAR geometry" if spec.mode == "geometry" else
                   "Extracting AprilTags")
            if spec.mode == "geometry":
                moving = next(name for name in spec.sessions if name != spec.reference)
                diagnostic = "geometry.json"
                alignment, provenance = _compute_geometry_pair(
                    job, moving, spec.reference, manual_start=spec.manual_start,
                    report_path=folder / diagnostic)
                (folder / diagnostic).write_text(json.dumps({**alignment, **provenance}, indent=2, allow_nan=False))
                transforms = {spec.reference: np.eye(4).tolist(), moving: alignment["T_target_source"]}
                corrections = {}
                check = alignment["validation"]
                forward, reverse = check["source_to_target"]["overlap"], check["target_to_source"]["overlap"]
                if spec.manual_start is not None:
                    notices.append("Manual start · locally checked against withheld surfaces; global ambiguity was not tested.")
                notices.append(f"Geometry only · withheld surface overlap: {forward:.0%} moving → reference, "
                               f"{reverse:.0%} reference → moving. No survey control.")
            elif len(spec.sessions) == 2:
                moving = next(name for name in spec.sessions if name != spec.reference)
                _, _, alignment = _compute_pairwise(
                    folder, job, moving, spec.reference, use_icp=spec.refine, strict_merge=True)
                transforms = {spec.reference: np.eye(4).tolist(), moving: alignment["T_target_source"]}
                corrections = {}
                diagnostic = "alignment.json"
                if spec.refine:
                    icp = alignment["icp"]
                    if icp["candidate_ok"]:
                        notices.append("Marker-gated ICP applied to the export. Review the overlap before use.")
                    else:
                        reason = icp.get("reason") or "no passing improvement"
                        notices.append(f"ICP not applied ({reason}); kept AprilTag alignment.")
            else:
                network = _compute_network(folder, job, spec.sessions, spec.reference,
                                           bundle_adjust=spec.refine, strict_merge=True)
                if not network["ready_for_export"]:
                    if network["merge_conflicting_links"]:
                        a, b = network["merge_conflicting_links"][0]
                        raise ValueError(f"Conflicting shared AprilTags between {a} and {b}")
                    if network["disconnected"]:
                        raise ValueError("Disconnected captures: " + ", ".join(network["disconnected"]))
                    raise ValueError("AprilTag network did not converge or contains inconsistent loops")
                transforms = network["T_reference_session"]
                corrections = network.get("submap_corrections", {})
                diagnostic = "network.json"
                if spec.refine:
                    notices.append(network.get("merge_refinement_warning") or
                                   "Submap refinement applied. Review the overlap before use.")

            clouds = []
            for i, name in enumerate(spec.sessions):
                _check_job_control(job)
                update(job, stage=f"Exporting {i+1}/{len(spec.sessions)}: {name}", progress=round(0.55 + 0.35 * i / max(1, len(spec.sessions)), 3))
                filename = f"cloud-{i:03d}.ply"
                report = export_capture(scan(name), folder / filename, stride=4,
                                        alignment=transforms[name], submap_corrections=corrections.get(name))
                clouds.append({"capture": name, "file": filename, "vertices": report["vertices"]})
            _check_job_control(job)
            update(job, stage="Combining aligned point clouds", progress=0.95)
            (folder / "merge.json").write_text(json.dumps({
                "schema_version": 1, "units": "m", "frame": "reference session (ARKit Y-up)",
                "reference": spec.reference, "method": "aligned aggregation (no deduplication)",
                "mode": spec.mode, "diagnostic": diagnostic, "clouds": clouds, "notices": notices,
            }, indent=2, allow_nan=False))
            vertices = aggregate_aligned_clouds([folder / c["file"] for c in clouds], folder / "merged.ply")
            update(job, state="complete", stage="Finished", progress=1.0, vertices=vertices, notices=notices)
        except JobCancelledError as exc:
            update(job, state="cancelled", stage="Cancelled", error=str(exc))
        except Exception as exc:
            update(job, state="failed", stage="Stopped", error=str(exc))

    @app.post("/api/merge")
    def submit_merge(spec: MergeRequest):
        try:
            if spec.workspace != str(root):
                raise ValueError("The active Studio workspace changed. Refresh captures before submitting.")
            if spec.mode == "geometry":
                if len(spec.sessions) != 2 or spec.sessions[0] == spec.sessions[1]:
                    raise ValueError("Geometry-only mode requires exactly two distinct captures")
            elif not 2 <= len(spec.sessions) <= 100 or len(set(spec.sessions)) != len(spec.sessions):
                raise ValueError("Select 2–100 distinct captures")
            if spec.reference not in spec.sessions:
                raise ValueError("Choose a reference among selected captures")
            if spec.manual_start is not None:
                manual = spec.manual_start
                if spec.mode != "geometry":
                    raise ValueError("Manual start is only available for geometry-only alignment")
                if (manual.reference.capture != spec.reference or manual.moving.capture == spec.reference
                        or manual.moving.capture not in spec.sessions):
                    raise ValueError("Manual previews must match the selected reference and moving captures")
                if len(manual.reference.indices) != len(manual.moving.indices):
                    raise ValueError("Manual start requires the same number of ordered points in each preview")
                if any(len(set(s.indices)) != len(s.indices) for s in (manual.reference, manual.moving)):
                    raise ValueError("Choose a different preview point for each manual pair")
            for name in spec.sessions:
                manifest = json.loads((scan(name) / "manifest.json").read_text())
                if manifest.get("state") != "complete":
                    raise ValueError(f"Only complete captures can be merged ({name})")
            if spec.mode == "apriltag" and not (registry_db.as_capture_registry()["markers"]
                                                or (root / "measured-markers.json").is_file()):
                raise ValueError("Enter measured AprilTag widths in Studio before merging captures")
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))
        with lock:
            if any(j["state"] in ("queued", "running") for j in jobs.values()):
                raise HTTPException(409, "A reconstruction is already active")
            job = uuid4().hex
            (output / job / "merge").mkdir(parents=True)
            _sync_create_job(job, kind="merge")
        executor.submit(run_merge, job, spec)
        return {"id": job}

    def completed_merge(job):
        folder = _completed_job_dir(job) / "merge"
        merged = folder / "merged.ply"
        if folder.is_symlink() or merged.is_symlink() or not merged.is_file():
            raise HTTPException(404)
        return folder

    @app.get("/api/merge/{job}/preview")
    def merge_preview(job: str):
        folder = completed_merge(job)
        try:
            count = len(json.loads((folder / "merge.json").read_text())["clouds"])
            if not 2 <= count <= 100:
                raise ValueError("Invalid merge result")
            clouds = [folder / f"cloud-{i:03d}.ply" for i in range(count)]
            return Response(sample_aligned_clouds(clouds), media_type="application/octet-stream")
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/merge/{job}/download")
    def merge_download(job: str):
        return FileResponse(completed_merge(job) / "merged.ply", filename=f"merged-{job}.ply")

    def _run_extend_network(folder, job, base_job, requested_sessions, allow_assisted, bundle_adjust=True, checkpoints=()):
        base_dir = output / base_job
        base_net = _load_alignment_as_network(base_job)
        base_poses = {s: np.asarray(T, float) for s, T in base_net["T_reference_session"].items()}
        reference = base_net["reference"]
        base_order = list(base_poses.keys())
        new_sessions = [s for s in requested_sessions if s not in base_poses]
        if not new_sessions:
            raise ValueError("Select at least one new capture not already in the base alignment")
        registry = load_registry()
        observations, extracted = {}, {}
        files = ["network.json"]
        reports = {}
        # Reuse existing session observations and exported PLY clouds without recomputing them.
        sid_to_name = {}
        for s in base_order:
            m = json.loads((scan(s) / "manifest.json").read_text())
            sid_to_name[m.get("session_id")] = s
        existing_sessions_json = {}
        for p in sorted(base_dir.glob("session-*.json")):
            d = json.loads(p.read_text())
            sname = sid_to_name.get(d.get("session_id"))
            if sname:
                existing_sessions_json[sname] = (p, d)
        for p_name in ("target.json", "source.json"):
            if (base_dir / p_name).is_file():
                d = json.loads((base_dir / p_name).read_text())
                sname = sid_to_name.get(d.get("session_id"))
                if sname:
                    existing_sessions_json[sname] = (base_dir / p_name, d)
        for i, name in enumerate(base_order):
            if name in existing_sessions_json:
                src_json, data = existing_sessions_json[name]
                shutil.copyfile(src_json, folder / f"session-{i:03d}.json")
            else:
                data = extract_cached(scan(name), registry)
                (folder / f"session-{i:03d}.json").write_text(json.dumps(data, indent=2, allow_nan=False))
            extracted[name] = data
            observations[name] = data["corners"]
            files.append(f"session-{i:03d}.json")
            out_ply = f"cloud-{i:03d}.ply"
            reused_ply = None
            cand_cloud = base_dir / f"cloud-{i:03d}.ply"
            if cand_cloud.is_file():
                reused_ply = cand_cloud
            elif len(base_order) == 2:
                pair_name = "target.ply" if name == reference else "source-aligned.ply"
                if (base_dir / pair_name).is_file():
                    reused_ply = base_dir / pair_name
            if reused_ply is not None:
                shutil.copyfile(reused_ply, folder / out_ply)
                reports[name] = {"reused_from": base_job}
            else:
                update(job, stage=f"Exporting missing cloud: {name}")
                reports[name] = export_capture(scan(name), folder / out_ply, stride=4, alignment=base_poses[name])
            files.append(out_ply)
        # Extract & align ONLY the newly added scan(s) against the existing fixed poses.
        for j_idx, name in enumerate(new_sessions):
            idx = len(base_order) + j_idx
            update(job, stage=f"Extracting new scan {j_idx+1}/{len(new_sessions)}: {name}")
            data = extract_cached(scan(name), registry)
            extracted[name] = data
            observations[name] = data["corners"]
            (folder / f"session-{idx:03d}.json").write_text(json.dumps(data, indent=2, allow_nan=False))
            files.append(f"session-{idx:03d}.json")
        poses = dict(base_poses)
        remaining = list(new_sessions)
        new_edges = _connect_remaining(job, poses, remaining, observations, allow_assisted=allow_assisted)
        all_sessions = base_order + new_sessions
        ready = len(remaining) == 0
        network = {
            "reference": reference,
            "units": "m",
            "base_job": base_job,
            "added_sessions": new_sessions,
            "T_reference_session": {s: T.tolist() for s, T in poses.items()},
            "disconnected": remaining,
            "edges": base_net.get("edges", []),
            "assisted_edges": list(base_net.get("assisted_edges", [])) + new_edges,
            "mode": "incremental_network",
            "ready_for_export": ready,
            "threshold_m": base_net.get("threshold_m", 0.015),
        }
        for key in ("submap_corrections", "landmarks", "submap_metrics", "submap_acceptance"):
            if key in base_net:
                network[key] = base_net[key]
        if not ready:
            network["diagnostic_summary"] = "; ".join(
                f"{s[:8]} accepted={sorted(extracted[s]['corners'].keys())}" for s in all_sessions
            )
            graph = build_connectivity_graph(extracted, registry, network=network)
            network["marker_connectivity"] = graph
            network["independent_validation"] = graph["independent_validation"]
            (folder / "network.json").write_text(json.dumps(network, indent=2, allow_nan=False))
            update(job, network=network, state="failed", stage="Incremental network rejected",
                   error=network["diagnostic_summary"], files=["network.json"])
            return
        if bundle_adjust:
            update(job, stage="Bundle adjusting newly added session submaps")
            ba = optimize_submaps(
                {s: scan(s) for s in poses}, poses, registry, reference,
                fixed_sessions=set(base_poses.keys()),
                existing_corrections=base_net.get("submap_corrections"),
            )
            if not apply_submap_proposal(network, ba, fixed_sessions=set(base_poses.keys()), checkpoints=checkpoints):
                reason = network["submap_validation"].get("reason") or "Submap refinement rejected"
                network["refinement_warning"] = (
                    f"Incremental submap refinement rejected ({reason}); preserved previously accepted alignment."
                )
        graph = build_connectivity_graph(extracted, registry, network=network)
        network["marker_connectivity"] = graph
        network["independent_validation"] = graph["independent_validation"]
        (folder / "network.json").write_text(json.dumps(network, indent=2, allow_nan=False))
        for j_idx, name in enumerate(new_sessions):
            idx = len(base_order) + j_idx
            update(job, stage=f"Exporting new cloud: {name}")
            out_ply = f"cloud-{idx:03d}.ply"
            reports[name] = export_capture(
                scan(name), folder / out_ply, stride=4, alignment=poses[name],
                submap_corrections=network.get("submap_corrections", {}).get(name),
            )
            files.append(out_ply)
        update(job, network=network, state="complete", stage=f"Integrated {len(new_sessions)} new scan(s)",
               reports=reports, files=files)

    def run_network(job, request):
        folder = output / job
        try:
            update(job,state="running",stage="Extracting markers")
            if request.base_job:
                _run_extend_network(folder, job, request.base_job, request.sessions, request.allow_assisted,
                                    bundle_adjust=request.bundle_adjust, checkpoints=request.checkpoints)
                return
            network = _compute_network(folder, job, request.sessions, request.reference,
                                       allow_assisted=request.allow_assisted, bundle_adjust=request.bundle_adjust,
                                       checkpoints=request.checkpoints,
                                       ba_level=request.ba_level,
                                       adaptive_submaps=request.adaptive_submaps,
                                       frames_per_submap=request.frames_per_submap,
                                       interpolate_submaps=request.interpolate_submaps)
            update(job,network=network)
            if not network["ready_for_export"]:
                update(job,state="failed",stage="Network rejected; inspect diagnostics",
                       error=network.get("diagnostic_summary","Disconnected sessions"),files=["network.json"])
                return
            reports,files = {},["network.json"]
            for i,name in enumerate(request.sessions):
                _check_job_control(job)
                update(job,stage=f"Exporting {i+1}/{len(request.sessions)}: {name}",progress=round(0.6 + 0.35 * i / max(1, len(request.sessions)), 3))
                filename=f"cloud-{i:03d}.ply"
                reports[name]=export_capture(scan(name),folder/filename,stride=4,
                                  alignment=network["T_reference_session"][name],
                                  submap_corrections=network.get("submap_corrections",{}).get(name))
                files.append(filename)
            update(job,state="complete",stage="Finished",progress=1.0,reports=reports,files=files)
        except JobCancelledError as e:
            update(job,state="cancelled",stage="Cancelled",error=str(e))
        except Exception as e:
            update(job,state="failed",stage="Stopped",error=str(e))

    @app.post("/api/network")
    def submit_network(request: NetworkRequest):
        try:
            if request.base_job:
                if not JOB_ID.fullmatch(request.base_job):
                    raise ValueError("Invalid base alignment job ID")
                base_net = _load_alignment_as_network(request.base_job)
                if not request.sessions or len(set(request.sessions)) != len(request.sessions):
                    raise ValueError("Select 1 or more distinct sessions to integrate")
                for name in request.sessions:
                    scan(name)
                new_ones = [s for s in request.sessions if s not in base_net["T_reference_session"]]
                if not new_ones:
                    raise ValueError("Select at least one new capture not already in the base alignment")
                if len(base_net["T_reference_session"]) + len(new_ones) > 100:
                    raise ValueError("Total sessions exceed 100-session limit")
            else:
                if not 2 <= len(request.sessions) <= 100 or len(set(request.sessions)) != len(request.sessions):
                    raise ValueError("Select 2-100 distinct sessions")
                if not request.reference or request.reference not in request.sessions:
                    raise ValueError("Include the reference among selected sessions")
                for name in request.sessions:
                    scan(name)
            if not registry_db.as_capture_registry()["markers"] and not (root/"measured-markers.json").is_file():
                raise ValueError("Missing measured marker registry")
        except ValueError as e:
            raise HTTPException(400,str(e))
        with lock:
            if any(j["state"] in ("queued","running") for j in jobs.values()):
                raise HTTPException(409,"A reconstruction is already active")
            job=uuid4().hex
            (output/job).mkdir()
            _sync_create_job(job, kind="network", files=[])
        executor.submit(run_network,job,request)
        return {"id":job}

    @app.get("/api/network/graph")
    def network_graph(sessions: str = "", job_id: str | None = None):
        try:
            net = _load_alignment_as_network(job_id) if job_id else None
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(400, str(exc))
        try:
            registry = load_registry()
        except OSError:
            registry = {"markers": []}
        requested = [s.strip() for s in sessions.split(",") if s.strip()]
        if not requested:
            if net and isinstance(net.get("T_reference_session"), dict):
                requested = list(net["T_reference_session"].keys())
            else:
                requested = [
                    item["name"]
                    for item in _scan_catalog(include_tags=False)
                    if item.get("state") == "complete"
                ][:100]
        try:
            extracted = {name: extract_cached(scan(name), registry) for name in requested}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(400, str(exc))
        graph = build_connectivity_graph(extracted, registry, network=net)
        graph["job_id"] = job_id
        graph["session_marker_reports"] = {
            name: extracted[name].get("marker_reports", {}) for name in requested
        }
        return graph

    def _load_alignment_as_network(job_id):
        net_path = output / job_id / "network.json"
        align_path = output / job_id / "alignment.json"
        if net_path.is_file() and not net_path.is_symlink():
            net = json.loads(net_path.read_text())
            validate_saved_network(net)
            return net
        if align_path.is_file() and not align_path.is_symlink():
            al = json.loads(align_path.read_text())
            if "source" not in al or "target" not in al or "T_target_source" not in al:
                raise ValueError("Pairwise alignment missing session identifiers")
            if al["source"] == al["target"]:
                raise ValueError("Pairwise alignment sessions must be distinct")
            metric_pose(al["T_target_source"])
            return {
                "ready_for_export": True,
                "units": "m",
                "reference": al["target"],
                "T_reference_session": {
                    al["target"]: np.eye(4).tolist(),
                    al["source"]: al["T_target_source"],
                },
            }
        raise ValueError("Alignment diagnostic file not found")

    def _find_base_tiles(base_scene_name):
        base_scene_dir = root / "scenes" / base_scene_name
        if not SCENE_NAME.fullmatch(base_scene_name) or base_scene_dir.is_symlink() or not (base_scene_dir / "scene.json").is_file():
            raise ValueError("Unknown base scene")
        meta = base_scene_dir / "studio-tiles.json"
        if meta.is_file() and not meta.is_symlink():
            tdir = root / "tiles" / json.loads(meta.read_text())["tiles_dir"]
            if (tdir / "tileset.json").is_file():
                return base_scene_dir, tdir
        target_sha = json.loads((base_scene_dir / "scene.json").read_text()).get("source_tileset_sha256")
        if not target_sha:
            raise ValueError(
                f"Scene '{base_scene_name}' is a 3D wall/floorplan scene without TSDF voxel tiles. "
                "Select 'New scene from scratch' for Surface reconstruction (or use Compose final scene for walls + objects)."
            )
        tiles_root = root / "tiles"
        if tiles_root.is_dir():
            for p in tiles_root.iterdir():
                ts = p / "tileset.json"
                if p.is_dir() and not p.is_symlink() and ts.is_file() and file_sha(ts) == target_sha:
                    return base_scene_dir, p
        raise ValueError("Base scene does not have matching TSDF tiles on disk")

    def _resolve_reconstruct_settings(req, allow_bounds_volume=None):
        op_mode = str(req.operation_mode or "full").strip().lower()
        if op_mode not in OPERATION_MODES:
            raise ValueError(f"Invalid operation_mode; expected one of {OPERATION_MODES}")
        if op_mode == "selected_region" and req.bounds is None:
            raise ValueError("Selected-region reconstruction requires 6-element metric bounds")
        if op_mode == "selected_room" and not str(req.room or "").strip():
            raise ValueError("Selected-room reconstruction requires a room name")
        if op_mode in ("texture_only", "incremental") and not req.base_scene:
            raise ValueError(f"{op_mode} mode requires an existing base_scene")

        fset = getattr(req, "model_fields_set", set())
        overrides = {}
        for key in ("voxel_mm", "tile_cells", "halo_cells", "frame_step", "min_confidence", "atlas_size", "bundle_adjust", "tsdf_backend"):
            val = getattr(req, key, None)
            if val is not None and (req.profile is None or key in fset):
                overrides[key] = val
        resolved = resolve_reconstruction_profile(
            profile=req.profile or "custom",
            overrides=overrides,
            bounds_volume_m3=allow_bounds_volume,
        )
        appearance_mode = "none" if (op_mode == "geometry_only" or not req.colorize) else req.appearance_mode
        if appearance_mode not in ("uv", "vertex", "none"):
            raise ValueError("Invalid appearance mode")
        if op_mode == "texture_only" and appearance_mode == "none":
            appearance_mode = "uv"
        return op_mode, resolved, appearance_mode

    def _select_room_sessions(room_name: str) -> list[str]:
        target_low = room_name.strip().lower()
        room_tags = {
            int(m["tag_id"])
            for m in registry_db.list()
            if str(m.get("room") or "").strip().lower() == target_low
        }
        matched = []
        for item in _scan_catalog(include_tags=True):
            if item.get("state") != "complete" or not item.get("has_depth"):
                continue
            label_low = str(item.get("label") or "").strip().lower()
            has_tag = bool(room_tags & set(item.get("tags") or []))
            if target_low in label_low or has_tag:
                matched.append(item["name"])
        return matched

    def run_reconstruct(job, req, network, base_info=None, resolved=None, op_mode="full", appearance_mode=None):
        folder = output / job
        tiles_dir = root / "tiles" / f"{req.scene_name}-{job[:8]}"
        tex_ckpt_dir = folder / "texture_checkpoints"
        evs = job_events.get(job)

        def _check_control():
            if evs is not None:
                if evs["cancel"].is_set():
                    raise JobCancelledError("Cancelled by operator")
                if evs["pause"].is_set():
                    raise JobPausedError("Paused by operator at checkpoint")

        try:
            captures = [scan(name) for name in req.sessions]
            _check_control()
            if len(req.sessions) > 1 and network is None:
                update(job, state="running", stage="Aligning sessions before reconstruction")
                if len(req.sessions) == 2:
                    _, _, al = _compute_pairwise(
                        folder, job, req.sessions[1], req.sessions[0], allow_assisted=True)
                    metric_pose(al["T_target_source"])
                    network = {
                        "ready_for_export": True,
                        "units": "m",
                        "reference": req.sessions[0],
                        "T_reference_session": {
                            req.sessions[0]: np.eye(4).tolist(),
                            req.sessions[1]: al["T_target_source"],
                        },
                    }
                else:
                    network = _compute_network(folder, job, req.sessions, req.sessions[0],
                                               allow_assisted=True, bundle_adjust=resolved["bundle_adjust"] if resolved else req.bundle_adjust)
                    if not network["ready_for_export"]:
                        raise ValueError("Multi-session network rejected: " + network.get("diagnostic_summary", "inspect network.json"))
            elif len(req.sessions) == 1 and network is None and (resolved["bundle_adjust"] if resolved else req.bundle_adjust):
                update(job, state="running", stage="Optimizing intra-session submaps (removing ARKit drift)")
                ba = optimize_submaps(
                    {req.sessions[0]: captures[0]},
                    {req.sessions[0]: np.eye(4)},
                    registry_db.as_capture_registry(),
                    req.sessions[0],
                )
                network = {
                    "ready_for_export": True,
                    "units": "m",
                    "reference": req.sessions[0],
                    "T_reference_session": {req.sessions[0]: np.eye(4).tolist()},
                }
                if not apply_submap_proposal(network, ba):
                    network["refinement_warning"] = (
                        f"Submap refinement rejected ({network['submap_validation'].get('reason')}); kept unadjusted trajectory."
                    )
                (folder / "network.json").write_text(json.dumps(network, indent=2, allow_nan=False))
                update(job, submap_validation=network["submap_validation"],
                       refinement_warning=network.get("refinement_warning"))
            _check_control()
            alignments = None if network is None else network["T_reference_session"]
            update(job, state="running", stage="Computing metric bounds")
            bounds = req.bounds if req.bounds is not None else estimate_bounds(captures, alignments)
            cfg = resolved or _resolve_reconstruct_settings(req)[1]
            mode = appearance_mode if appearance_mode is not None else ("none" if not req.colorize else req.appearance_mode)
            scene_dir = root / "scenes" / req.scene_name
            base_scene_dir, base_tiles_dir = base_info if base_info else (None, None)

            def cb(done, total, msg):
                _check_control()
                update(job, stage=msg, progress=round(done / max(1, total), 3))

            existing_tileset = tiles_dir / "tileset.json"
            resumed_completed_tiles = False
            if op_mode == "texture_only" and base_tiles_dir is not None:
                tiles_dir = base_tiles_dir
                tiles_res = json.loads((tiles_dir / "tileset.json").read_text())
                reused_tiles_count = len(tiles_res.get("tiles", []))
                recomputed_tiles_count = 0
                update(job, stage=f"Re-baking {mode} textures on existing TSDF tiles")
            elif existing_tileset.is_file():
                cand_ts = json.loads(existing_tileset.read_text())
                if cand_ts.get("state") == "complete":
                    tiles_res = cand_ts
                    reused_tiles_count = len(tiles_res.get("tiles", []))
                    recomputed_tiles_count = 0
                    resumed_completed_tiles = True
                    job_store.append_log(job, f"Reusing completed TSDF tiles checkpoint ({reused_tiles_count} tiles)")
            if op_mode != "texture_only" and not resumed_completed_tiles:
                if base_tiles_dir is not None:
                    update(job, stage=f"Incrementally extending TSDF tiles from {base_scene_dir.name}")
                    tiles_res = extend_tiles(base_tiles_dir, captures, tiles_dir, bounds=bounds, network=network, progress=cb, backend=cfg["tsdf_backend"])
                    reused_tiles_count = tiles_res.get("reused_tiles")
                    recomputed_tiles_count = tiles_res.get("recomputed_tiles")
                else:
                    update(job, stage=f"Integrating TSDF tiles ({cfg['voxel_mm']:g} mm, {cfg['tsdf_backend']})")
                    tiles_res = run_tiles(
                        captures, tiles_dir, bounds,
                        voxel=cfg["voxel_mm"] / 1000.0,
                        cells=cfg["tile_cells"],
                        halo=cfg["halo_cells"],
                        network=network,
                        confidence=cfg["min_confidence"],
                        frame_step=cfg["frame_step"],
                        progress=cb,
                        backend=cfg["tsdf_backend"],
                        profile_provenance=cfg,
                        weld_seams=bool(getattr(req, "weld_seams", False)),
                    )
                    reused_tiles_count = tiles_res.get("reused_tiles")
                    recomputed_tiles_count = tiles_res.get("recomputed_tiles")
            update(job, tile_checkpoints={"completed_tiles": len(tiles_res.get("tiles", [])), "tiles_dir": tiles_dir.name})
            _check_control()
            if mode in ("uv", "vertex"):
                msg = ("Baking photographic UV textures & exporting GLB scene"
                       if mode == "uv" else "Projecting photographic vertex colors & exporting GLB scene")
                update(job, stage=msg)
                tex_base_scene = None if op_mode == "texture_only" else base_scene_dir
                tex_base_tiles = None if op_mode == "texture_only" else base_tiles_dir
                eff_mask_mode = normalize_tag_mask_mode(getattr(req, "tag_mask_mode", None), mask_tags=req.mask_tags)
                scene_res = export_colored_scene(
                    tiles_dir, captures, scene_dir,
                    building=req.building, floor=req.floor, room=req.room,
                    base_scene=tex_base_scene, base_tiles=tex_base_tiles, progress=cb,
                    mode=mode, atlas_size=cfg["atlas_size"], mask_tags=req.mask_tags, harmonize=req.harmonize,
                    tag_mask_mode=eff_mask_mode,
                    block_size=int(getattr(req, "block_size", 256)),
                    white_balance=bool(getattr(req, "white_balance", True)),
                    multi_band=bool(getattr(req, "multi_band", False)),
                    compress_ktx2=bool(getattr(req, "compress_ktx2", False)),
                    checkpoint_dir=tex_ckpt_dir,
                    cancel_event=lambda: evs is not None and (evs["cancel"].is_set() or evs["pause"].is_set()),
                )
            else:
                update(job, stage="Generating LOD GLB streaming scene")
                scene_res = export_lod(tiles_dir, scene_dir,
                                       building=req.building, floor=req.floor, room=req.room,
                                       base_scene=base_scene_dir, base_tiles=base_tiles_dir)
            (scene_dir / "studio-tiles.json").write_text(json.dumps({"tiles_dir": tiles_dir.name}))
            tex_blocks = len(list(tex_ckpt_dir.glob("*/block_*.npz"))) if tex_ckpt_dir.is_dir() else 0
            update(job, state="complete", stage="Finished", progress=1.0,
                   scene_name=req.scene_name,
                   profile=cfg["profile_id"],
                   operation_mode=op_mode,
                   backend=tiles_res.get("backend"),
                   triangles=tiles_res["triangles"],
                   tiles=len(scene_res["tiles"]),
                   reused_tiles=reused_tiles_count,
                   recomputed_tiles=recomputed_tiles_count,
                   boundary_consistency=tiles_res.get("boundary_consistency"),
                   texture_checkpoints={"blocks_cached": tex_blocks},
                   bounds=bounds)
        except (JobPausedError, JobCancelledError, BakingCancelledError) as ctrl_exc:
            is_cancel = isinstance(ctrl_exc, JobCancelledError) or (evs is not None and evs["cancel"].is_set())
            t_meshes = len(list(tiles_dir.glob("tile-*/mesh.ply"))) if tiles_dir.is_dir() else 0
            tex_blocks = len(list(tex_ckpt_dir.glob("*/block_*.npz"))) if tex_ckpt_dir.is_dir() else 0
            update(
                job,
                state="cancelled" if is_cancel else "paused",
                stage="Cancelled" if is_cancel else "Paused at checkpoint",
                error=str(ctrl_exc),
                tile_checkpoints={"meshes_on_disk": t_meshes, "tiles_dir": tiles_dir.name},
                texture_checkpoints={"blocks_cached": tex_blocks},
            )
        except Exception as e:
            update(job, state="failed", stage="Stopped", error=str(e))

    @app.get("/api/reconstruction/profiles")
    def reconstruction_profiles():
        return list_profiles_payload()

    @app.post("/api/reconstruct/estimate")
    def estimate_reconstruct(req: EstimateRequest):
        try:
            op_mode, cfg, app_mode = _resolve_reconstruct_settings(req)
            network = None
            sessions = list(req.sessions)
            if op_mode == "selected_room" and not sessions:
                sessions = _select_room_sessions(req.room)
            if req.network_job:
                if not JOB_ID.fullmatch(req.network_job):
                    raise ValueError("Invalid alignment job ID")
                network = _load_alignment_as_network(req.network_job)
                if not sessions:
                    sessions = list(network["T_reference_session"].keys())
            if req.base_scene:
                _, base_tiles_dir = _find_base_tiles(req.base_scene)
                base_sources = [s["name"] for s in json.loads((base_tiles_dir / "tileset.json").read_text())["sources"]]
                for bname in base_sources:
                    if bname not in sessions:
                        sessions.append(bname)
            if not sessions:
                raise ValueError("Select one or more sessions to estimate")
            captures = [scan(name) for name in sessions]
            alignments = None if network is None else network["T_reference_session"]
            bounds = req.bounds if req.bounds is not None else estimate_bounds(captures, alignments)
            if req.profile == "auto_hardware":
                vol_m3 = float(np.prod(np.asarray(bounds[3:], float) - np.asarray(bounds[:3], float)))
                _, cfg, app_mode = _resolve_reconstruct_settings(req, allow_bounds_volume=vol_m3)
            est = estimate_reconstruction_workload(
                captures,
                bounds,
                voxel_m=cfg["voxel_mm"] / 1000.0,
                tile_cells=cfg["tile_cells"],
                halo_cells=cfg["halo_cells"],
                frame_step=cfg["frame_step"],
                atlas_size=cfg["atlas_size"],
                appearance_mode=app_mode,
                tsdf_backend=cfg["tsdf_backend"],
                network=network,
                operation_mode=op_mode,
            )
            est["profile"] = cfg
            est["bounds"] = [round(float(x), 4) for x in bounds]
            est["sessions"] = sessions
            return est
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/reconstruct")
    def submit_reconstruct(req: ReconstructRequest):
        try:
            if not SCENE_NAME.fullmatch(req.scene_name):
                raise ValueError("Invalid scene name")
            op_mode, cfg, app_mode = _resolve_reconstruct_settings(req)
            scene_dir = root / "scenes" / req.scene_name
            if scene_dir.exists():
                raise ValueError("Scene name already exists; choose a new scene name")
            network = None
            if op_mode == "selected_room" and not req.sessions:
                req.sessions = _select_room_sessions(req.room)
                if not req.sessions:
                    raise ValueError(f"No complete captures found matching room {req.room!r}")
            if req.network_job:
                if not JOB_ID.fullmatch(req.network_job):
                    raise ValueError("Invalid alignment job ID")
                network = _load_alignment_as_network(req.network_job)
                if not req.sessions:
                    req.sessions = list(network["T_reference_session"].keys())
            base_info = None
            if req.base_scene:
                base_scene_dir, base_tiles_dir = _find_base_tiles(req.base_scene)
                base_info = (base_scene_dir, base_tiles_dir)
                base_sources = [s["name"] for s in json.loads((base_tiles_dir / "tileset.json").read_text())["sources"]]
                for bname in base_sources:
                    if bname not in req.sessions:
                        req.sessions.append(bname)
            if not req.sessions or len(set(req.sessions)) != len(req.sessions):
                raise ValueError("Select one or more distinct sessions (or pick an alignment job)")
            for name in req.sessions:
                p = scan(name)
                m = json.loads((p / "manifest.json").read_text())
                if m.get("state") != "complete":
                    raise ValueError(f"Only complete captures can be reconstructed ({name})")
            if len(req.sessions) > 1:
                if network is None:
                    # Reuse the newest matching alignment on disk if present; otherwise auto-align if markers are registered.
                    candidates = sorted(
                        (d for d in output.iterdir() if JOB_ID.fullmatch(d.name) and d.is_dir() and not d.is_symlink()),
                        key=lambda d: d.stat().st_mtime, reverse=True)
                    for cand in candidates:
                        try:
                            net = _load_alignment_as_network(cand.name)
                            if all(s in net.get("T_reference_session", {}) for s in req.sessions):
                                network = net
                                break
                        except ValueError:
                            continue
                    if network is None and not registry_db.as_capture_registry()["markers"] and not (root / "measured-markers.json").is_file():
                        raise ValueError("No alignment job found and marker registry is empty. Enter measured tag width (mm) in 'Measured AprilTag registry' first.")
                if network is not None:
                    missing = [s for s in req.sessions if s not in network.get("T_reference_session", {})]
                    if missing:
                        raise ValueError(
                            f"Alignment does not cover all selected sessions (missing: {', '.join(missing)}). "
                            "Leave 'Alignment job' on 'Auto-detect / align from markers' or run Multi-session network on all selected scans."
                        )
            if req.bounds is not None:
                if len(req.bounds) != 6 or any(not isinstance(x, (int, float)) for x in req.bounds):
                    raise ValueError("Bounds must be 6 numbers")
        except ValueError as e:
            raise HTTPException(400, str(e))
        with lock:
            if any(j["state"] in ("queued", "running") for j in jobs.values()):
                raise HTTPException(409, "A reconstruction is already active")
            job = uuid4().hex
            (output / job).mkdir()
            payload_data = {
                "request": req.model_dump(),
                "network_job": req.network_job,
                "base_scene": req.base_scene,
                "resolved": cfg,
                "op_mode": op_mode,
                "app_mode": app_mode,
            }
            _sync_create_job(job, kind="reconstruct", payload=payload_data, scene_name=req.scene_name)
        executor.submit(run_reconstruct, job, req, network, base_info, cfg, op_mode, app_mode)
        return {"id": job, "profile": cfg["profile_id"], "operation_mode": op_mode}

    @app.post("/api/cad/register")
    def register_cad_plan(req: CADRegisterRequest):
        try:
            res = register_cad_to_scan(
                req.controls,
                req.checkpoints,
                planar_2d=req.planar_2d,
                allow_similarity=req.allow_similarity,
                uncalibrated_drawing=req.uncalibrated_drawing,
                threshold_m=req.threshold_mm / 1000.0,
            )
            res["plan_name"] = req.plan_name
            (root / "cad_registration.json").write_text(json.dumps(res, indent=2, allow_nan=False))
            return res
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/cad/compare")
    def compare_cad_layers(req: CADCompareRequest):
        try:
            cad_path = None
            cad_data = None
            if req.plan_name:
                cp = plans / req.plan_name
                if Path(req.plan_name).name != req.plan_name or not req.plan_name.endswith(".dxf") or cp.is_symlink() or not cp.is_file():
                    raise ValueError("Invalid CAD plan name")
                cad_path = cp
                cad_data = read_plan(cp, req.meters_per_unit)

            T_sc = req.T_scan_cad
            if T_sc is None and (root / "cad_registration.json").is_file():
                T_sc = json.loads((root / "cad_registration.json").read_text()).get("T_scan_cad")

            lidar_fp = None
            if req.lidar_floorplan_stem:
                fp_file = plans / f"{_safe_plan_stem(req.lidar_floorplan_stem, 'floorplan')}.plan.json"
                if fp_file.is_file() and not fp_file.is_symlink():
                    lidar_fp = json.loads(fp_file.read_text())

            rp_model = None
            if req.roomplan_name:
                rp_file = plans / req.roomplan_name
                if Path(req.roomplan_name).name != req.roomplan_name or rp_file.is_symlink() or not rp_file.is_file():
                    raise ValueError("Invalid RoomPlan name")
                rp_raw = json.loads(rp_file.read_text())
                rp_model = parse_roomplan(rp_raw) if isinstance(rp_raw.get("walls"), list) and rp_raw["walls"] and "dimensions" in rp_raw["walls"][0] else rp_raw

            rec_scene = None
            if req.scene_name and SCENE_NAME.fullmatch(req.scene_name):
                sc_file = root / "scenes" / req.scene_name / "scene.json"
                if sc_file.is_file():
                    rec_scene = json.loads(sc_file.read_text())

            return build_cad_visual_comparison(
                cad_path,
                cad_data=cad_data,
                T_scan_cad=T_sc,
                lidar_floorplan=lidar_fp,
                roomplan_model=rp_model,
                reconstruction_scene=rec_scene,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/hierarchy")
    def get_hierarchy_index():
        return hierarchy_db.get_index()

    @app.post("/api/hierarchy/building")
    def add_hierarchy_building(req: HierarchyBuildingRequest):
        try:
            return hierarchy_db.add_building(
                req.name,
                building_uuid=req.building_uuid,
                metric_reference=req.metric_reference,
                local_origin_m=req.local_origin_m,
                T_project_building=req.T_project_building,
                visible=req.visible,
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/hierarchy/floor")
    def add_hierarchy_floor(req: HierarchyFloorRequest):
        try:
            return hierarchy_db.add_floor(
                req.building_uuid,
                req.name,
                floor_uuid=req.floor_uuid,
                elevation_m=req.elevation_m,
                local_origin_m=req.local_origin_m,
                T_building_floor=req.T_building_floor,
                visible=req.visible,
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/hierarchy/room")
    def add_hierarchy_room(req: HierarchyRoomRequest):
        try:
            return hierarchy_db.add_room(
                req.building_uuid,
                req.floor_uuid,
                req.name,
                room_uuid=req.room_uuid,
                local_origin_m=req.local_origin_m,
                T_floor_room=req.T_floor_room,
                bounds_m=req.bounds_m,
                visible=req.visible,
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/hierarchy/room/{room_uuid}/attach")
    def attach_hierarchy_room_content(room_uuid: str, body: dict):
        try:
            return hierarchy_db.attach_room_content(
                room_uuid,
                capture_sessions=body.get("capture_sessions"),
                reference_markers=body.get("reference_markers"),
                room_geometry_version=body.get("room_geometry_version"),
                architectural_element_version=body.get("architectural_element_version"),
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/hierarchy/object")
    def add_hierarchy_object(req: HierarchyObjectRequest):
        try:
            inv_meta = req.inventory_metadata
            if inv_meta is None and req.inventory_id:
                inv_meta = inventory_adapter.lookup(req.inventory_id)
            return hierarchy_db.add_or_update_object(
                req.room_uuid,
                req.object_id,
                object_uuid=req.object_uuid,
                coexistence_mode=req.coexistence_mode,
                local_origin_m=req.local_origin_m,
                T_room_object=req.T_room_object,
                visible=req.visible,
                object_version=req.object_version,
                photogrammetry=req.photogrammetry,
                textures=req.textures,
                detail_version=req.detail_version,
                inventory_metadata=inv_meta,
            )
        except PermissionError as exc:
            raise HTTPException(403, str(exc))
        except (ValueError, KeyError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/hierarchy/visibility")
    def set_hierarchy_visibility(req: HierarchyVisibilityRequest):
        try:
            return hierarchy_db.set_visibility(
                visible=req.visible,
                building_uuid=req.building_uuid,
                floor_uuid=req.floor_uuid,
                room_uuid=req.room_uuid,
                object_uuid=req.object_uuid,
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/hierarchy/stream")
    def stream_hierarchy_scene(req: HierarchyStreamRequest):
        try:
            return hierarchy_db.stream_selective(
                building_uuid=req.building_uuid,
                floor_uuid=req.floor_uuid,
                room_uuid=req.room_uuid,
                object_uuids=req.object_uuids,
                layers=req.layers,
                bounds_m=req.bounds_m,
                visible_only=req.visible_only,
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/compose/hybrid")
    def compose_hybrid_route(req: ComposeSceneRequest):
        if not SCENE_NAME.fullmatch(req.base_scene) or not SCENE_NAME.fullmatch(req.scene_name):
            raise HTTPException(400, "Invalid scene name")
        base_dir = root / "scenes" / req.base_scene
        out_dir = root / "scenes" / req.scene_name
        if not (base_dir / "scene.json").is_file():
            raise HTTPException(404, "Base scene not found")
        try:
            spec = req.model_dump()
            res = compose_hybrid_room_scene(root, base_dir, spec, out_dir, coexistence_mode=req.coexistence_mode)
        except (ValueError, KeyError, OSError) as exc:
            raise HTTPException(400, str(exc))
        return {
            "scene_name": req.scene_name,
            "coexistence_mode": res["coexistence_mode"],
            "tiles": len(res["tiles"]),
            "objects": len(res.get("objects", [])),
            "hybrid_layers": res.get("hybrid_layers"),
        }

    @app.get("/api/inventory/config")
    def get_inventory_config():
        return inventory_adapter.get_status()

    @app.post("/api/inventory/config")
    def update_inventory_config(body: dict):
        try:
            return inventory_adapter.configure(body)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/inventory/lookup/{inventory_id}")
    def lookup_inventory_item(inventory_id: str):
        try:
            return inventory_adapter.lookup(inventory_id)
        except PermissionError as exc:
            raise HTTPException(403, str(exc))
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/validation/measurements")
    def list_validation_measurements():
        return validation_db.list()

    @app.post("/api/validation/measurements")
    def add_validation_measurement(item: dict):
        try:
            return validation_db.add(item)
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc))

    @app.delete("/api/validation/measurements/{item_id}")
    def delete_validation_measurement(item_id: str):
        if not validation_db.remove(item_id):
            raise HTTPException(404, "Measurement not found")
        return {"ok": True}

    @app.post("/api/validation/report")
    def build_validation_report_route(req: ValidationReportRequest):
        try:
            fitted = {}
            uncertainty = {}
            if req.network_job:
                if not JOB_ID.fullmatch(req.network_job):
                    raise ValueError("Invalid network job ID")
                net = _load_alignment_as_network(req.network_job)
                sm_m = net.get("submap_metrics") or {}
                fitted["network_edges_rmse_m"] = [e.get("global_rmse_m") for e in net.get("edges", []) if e.get("consistent")]
                fitted["submap_reproj_rmse_px"] = sm_m.get("final_reproj_rmse_px")
                fitted["submap_icp_rmse_m"] = sm_m.get("final_icp_rmse_m")
                uncertainty = {
                    "ba_condition_number": sm_m.get("condition_number"),
                    "mean_translation_sigma_m": sm_m.get("mean_translation_sigma_m"),
                    "mean_rotation_sigma_deg": sm_m.get("mean_rotation_sigma_deg"),
                }
            if req.cad_registration:
                fitted["cad_fitted_control_rmse_m"] = (req.cad_registration.get("fitted_control_residuals") or {}).get("rmse_m")
            return generate_validation_report(
                validation_db.list(),
                fitted_residuals=fitted,
                uncertainty_indicators=uncertainty,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/validation/two-room/template")
    def get_two_room_validation_template():
        return create_two_room_protocol_template()

    @app.post("/api/validation/two-room")
    def evaluate_two_room_validation_route(body: dict):
        try:
            return evaluate_two_room_validation(body)
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/imports/inspect")
    def inspect_import_paths(body: dict):
        paths = body.get("paths") or []
        if not isinstance(paths, list):
            raise HTTPException(400, "paths must be a list")
        return {"results": import_manager.inspect_paths(paths)}

    @app.post("/api/imports/batch")
    def batch_import_paths(body: dict):
        paths = body.get("paths") or []
        if not isinstance(paths, list) or not paths:
            raise HTTPException(400, "Provide a non-empty list of capture paths")
        return import_manager.batch_import(paths)

    @app.get("/api/imports/watched")
    def list_watched_import_dirs():
        return {"watched_dirs": import_manager.list_watched_dirs()}

    @app.post("/api/imports/watched")
    def set_watched_import_dirs(body: dict):
        dirs = body.get("watched_dirs")
        if not isinstance(dirs, list):
            raise HTTPException(400, "watched_dirs must be a list")
        try:
            return {"watched_dirs": import_manager.set_watched_dirs(dirs)}
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/imports/scan")
    def scan_watched_imports():
        return import_manager.scan_watched_directories()

    @app.post("/api/scenes/{scene_name}/export")
    def export_scene_formats(scene_name: str, req: SceneExportRequest):
        if not SCENE_NAME.fullmatch(scene_name):
            raise HTTPException(400, "Invalid scene name")
        sc_dir = root / "scenes" / scene_name
        if sc_dir.is_symlink() or not (sc_dir / "scene.json").is_file():
            raise HTTPException(404, "Scene not found")
        raw_out = (req.output_name or scene_name).strip()
        clean_out = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw_out).strip(".-") or scene_name
        if not SCENE_NAME.fullmatch(clean_out):
            raise HTTPException(400, "Invalid export output name")
        out_dir = root / "exports" / clean_out
        if out_dir.is_symlink():
            raise HTTPException(409, "Invalid export directory symlink")
        formats = req.formats or list(ALL_EXPORT_FORMATS)
        try:
            report = export_scene_bundle(
                sc_dir,
                out_dir,
                formats,
                section_axis=req.section_axis,
                section_coord_m=req.section_coord_m,
            )
            return report
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/scenes/{scene_name}/stream-plan")
    def plan_scene_streaming(scene_name: str, req: StreamPlanRequest):
        if not SCENE_NAME.fullmatch(scene_name):
            raise HTTPException(400, "Invalid scene name")
        sc_dir = root / "scenes" / scene_name
        if sc_dir.is_symlink() or not (sc_dir / "scene.json").is_file():
            raise HTTPException(404, "Scene not found")
        try:
            streamer = SpatialSceneStreamer.from_scene_dir(sc_dir)
            return streamer.plan_frame(
                req.eye,
                req.target,
                viewport_height=req.viewport_height,
                aspect=req.aspect,
                fov_deg=req.fov_deg,
                max_sse_px=req.max_sse_px,
                memory_budget_bytes=req.memory_budget_bytes,
                max_assets=req.max_assets,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/experimental/splats")
    def list_experimental_splats():
        splat_root = root / "experimental_splats"
        items = []
        if splat_root.is_dir():
            for d in sorted(splat_root.iterdir()):
                if not d.is_dir() or d.is_symlink():
                    continue
                mf = d / "splat-manifest.json"
                if mf.is_file():
                    try:
                        data = json.loads(mf.read_text(encoding="utf-8"))
                        items.append({"name": d.name, **data})
                    except Exception:
                        continue
        return {"splats": items}

    @app.post("/api/experimental/splats")
    def create_experimental_splats(req: ExperimentalSplatsRequest):
        if not SCENE_NAME.fullmatch(req.name):
            raise HTTPException(400, "Invalid splat dataset name")
        splat_dir = root / "experimental_splats" / req.name
        if splat_dir.is_symlink():
            raise HTTPException(409, "Invalid splat directory symlink")
        net = None
        if req.network_job:
            if not JOB_ID.fullmatch(req.network_job):
                raise HTTPException(400, "Invalid alignment job ID")
            net = _load_alignment_as_network(req.network_job)
            sess_names = req.sessions or list((net.get("T_reference_session") or {}).keys())
        else:
            sess_names = req.sessions
        if not sess_names:
            raise HTTPException(400, "Provide sessions or network_job for experimental splats")
        caps = [scan(name) for name in sess_names]
        try:
            return build_experimental_splats(
                caps,
                splat_dir,
                network=net,
                frame_step=req.frame_step,
                max_gaussians=req.max_gaussians,
                min_confidence=req.min_confidence,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/experimental/splats/{name}/preview")
    def get_experimental_splat_preview(name: str):
        if not SCENE_NAME.fullmatch(name):
            raise HTTPException(400, "Invalid splat dataset name")
        splat_dir = root / "experimental_splats" / name
        if splat_dir.is_symlink() or not (splat_dir / "splats.ply").is_file():
            raise HTTPException(404, "Experimental splat dataset not found")
        try:
            return Response(content=load_splat_preview_bytes(splat_dir), media_type="application/octet-stream")
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/external-photos")
    def list_external_photo_datasets():
        ext_root = root / "external_photos"
        datasets = []
        if ext_root.is_dir():
            for d in sorted(ext_root.iterdir()):
                if not d.is_dir() or d.is_symlink():
                    continue
                mf = d / "dataset.json"
                if mf.is_file():
                    try:
                        datasets.append(json.loads(mf.read_text(encoding="utf-8")))
                    except Exception:
                        continue
        return {"datasets": datasets}

    @app.post("/api/external-photos/import")
    def import_external_photos_route(req: ExternalPhotosImportRequest):
        net = None
        if req.network_job:
            if not JOB_ID.fullmatch(req.network_job):
                raise HTTPException(400, "Invalid network job ID")
            net = _load_alignment_as_network(req.network_job)
        try:
            return import_external_camera_photos(
                root,
                req.paths,
                req.dataset_name,
                reference_session=req.reference_session,
                network=net,
                fov_deg=req.fov_deg,
                max_reproj_rmse_px=req.max_reproj_rmse_px,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/external-photos/{dataset}/detect-tags")
    def redetect_external_photos_route(dataset: str, req: ExternalPhotosDetectRequest):
        if not DATASET_NAME_RE.fullmatch(dataset):
            raise HTTPException(400, "Invalid dataset name")
        net = None
        if req.network_job:
            if not JOB_ID.fullmatch(req.network_job):
                raise HTTPException(400, "Invalid network job ID")
            net = _load_alignment_as_network(req.network_job)
        try:
            return redetect_external_dataset_tags(
                root,
                dataset,
                reference_session=req.reference_session,
                network=net,
                max_reproj_rmse_px=req.max_reproj_rmse_px,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/external-photos/{dataset}/bake-texture")
    def bake_external_photos_route(dataset: str, req: ExternalPhotosBakeRequest):
        if not DATASET_NAME_RE.fullmatch(dataset):
            raise HTTPException(400, "Invalid dataset name")
        try:
            return bake_external_photos_onto_scene(
                root,
                dataset,
                req.target_scene,
                req.output_scene,
                atlas_size=req.atlas_size,
                block_size=req.block_size,
                tag_mask_mode=req.tag_mask_mode,
                white_balance=req.white_balance,
                harmonize=req.harmonize,
                multi_band=req.multi_band,
                compress_ktx2=req.compress_ktx2,
                depth_tolerance_m=req.depth_tolerance_m,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/diagnostics")
    def studio_diagnostics():
        return {
            **collect_system_diagnostics(root, job_store.list_jobs(limit=25)),
            "resource_limits": job_store.get_resource_limits(),
        }

    @app.get("/api/settings/resources")
    def get_resource_settings():
        return job_store.get_resource_limits()

    @app.post("/api/settings/resources")
    def update_resource_settings(body: dict):
        return job_store.set_resource_limits(body)

    @app.get("/api/jobs")
    def list_all_jobs():
        return job_store.list_jobs(limit=100)

    @app.get("/api/jobs/{job}")
    def status(job: str):
        with lock:
            if job in jobs:
                return dict(jobs[job])
        rec = job_store.get_job(job)
        if rec is None:
            raise HTTPException(404)
        return rec

    @app.get("/api/jobs/{job}/logs")
    def job_logs(job: str):
        if job_store.get_job(job) is None and job not in jobs:
            raise HTTPException(404)
        return job_store.get_logs(job, limit=300)

    @app.post("/api/jobs/{job}/cancel")
    def cancel_job(job: str):
        procs_to_stop = []
        with lock:
            rec = jobs.get(job) or job_store.get_job(job)
            if rec is None:
                raise HTTPException(404)
            evs = job_events.get(job)
            if evs is not None:
                evs["cancel"].set()
                procs_to_stop = list(evs.get("processes", []))
            if rec["state"] in ("queued", "paused"):
                updated = job_store.update_job(job, state="cancelled", stage="Cancelled")
                if updated:
                    jobs[job] = updated
                return jobs[job]
            job_store.append_log(job, "Cancellation requested by operator", level="WARN")
        for proc in procs_to_stop:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except OSError:
                pass
        with lock:
            return dict(jobs.get(job) or job_store.get_job(job))

    @app.post("/api/jobs/{job}/kill")
    def kill_job(job: str):
        nonlocal executor
        procs_to_kill = []
        with lock:
            rec = jobs.get(job) or job_store.get_job(job)
            if rec is None:
                raise HTTPException(404)
            evs = job_events.get(job)
            if evs is not None:
                evs["cancel"].set()
                evs.setdefault("kill", evs["cancel"]).set()
                procs_to_kill = list(evs.get("processes", []))
            if rec["state"] in ("queued", "running", "paused"):
                updated = job_store.update_job(
                    job,
                    state="cancelled",
                    stage="Killed by operator",
                    error="Force-killed by operator",
                )
                if updated:
                    jobs[job] = updated
                job_store.append_log(job, "Job force-killed by operator", level="WARN")
                if rec["state"] == "running":
                    old_exec = executor
                    executor = ThreadPoolExecutor(max_workers=1)
                    old_exec.shutdown(wait=False, cancel_futures=True)
        for proc in procs_to_kill:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            except OSError:
                pass
        with lock:
            return dict(jobs.get(job) or job_store.get_job(job))

    @app.post("/api/jobs/{job}/pause")
    def pause_job(job: str):
        with lock:
            rec = jobs.get(job) or job_store.get_job(job)
            if rec is None:
                raise HTTPException(404)
            if rec["kind"] != "reconstruct":
                raise HTTPException(400, "Pause is supported for reconstruction jobs cleanly at tile/texture checkpoints")
            if job in job_events:
                job_events[job]["pause"].set()
            if rec["state"] == "queued":
                updated = job_store.update_job(job, state="paused", stage="Paused before execution")
                if updated:
                    jobs[job] = updated
                return jobs[job]
            job_store.append_log(job, "Pause requested by operator", level="INFO")
            return rec

    @app.post("/api/jobs/{job}/resume")
    def resume_job(job: str):
        if not JOB_ID.fullmatch(job):
            raise HTTPException(404)
        with lock:
            rec = job_store.get_job(job)
            if rec is None:
                raise HTTPException(404)
            if rec["kind"] != "reconstruct":
                raise HTTPException(400, "Only reconstruction jobs support checkpoint resume")
            if rec["state"] not in ("paused", "failed", "cancelled"):
                raise HTTPException(409, f"Job state {rec['state']!r} is not resumable")
            if any(j["state"] in ("queued", "running") for j in jobs.values()):
                raise HTTPException(409, "Another reconstruction job is active")
            payload = job_store.get_payload(job)
            if not payload or "request" not in payload:
                raise HTTPException(400, "Job has no persisted recovery payload")
            from threading import Event
            job_events[job] = {"cancel": Event(), "pause": Event(), "kill": Event(), "processes": []}
            updated = job_store.update_job(job, state="queued", stage="Resuming from checkpoints", error=None)
            jobs[job] = updated
            req = ReconstructRequest(**payload["request"])
            net = _load_alignment_as_network(payload["network_job"]) if payload.get("network_job") else None
            b_info = _find_base_tiles(payload["base_scene"]) if payload.get("base_scene") else None
            cfg = payload.get("resolved")
            op_m = payload.get("op_mode", "full")
            app_m = payload.get("app_mode", "uv")
        executor.submit(run_reconstruct, job, req, net, b_info, cfg, op_m, app_m)
        return updated

    @app.get("/api/jobs/{job}/files/{name}")
    def download(job: str,name: str):
        if name not in {"source.json","target.json","alignment.json","target.ply","source-aligned.ply","network.json","model.usdz","objectcapture.jsonl"} and not re.fullmatch(r"(?:cloud-\d{3}\.ply|session-\d{3}\.json)",name):
            raise HTTPException(404)
        if not JOB_ID.fullmatch(job):
            raise HTTPException(404)
        with lock:
            if job in jobs and jobs[job]["state"] not in ("complete","failed"):
                raise HTTPException(404)
        p = output/job/name
        if name in {"model.usdz", "objectcapture.jsonl"}:
            if output.is_symlink() or p.parent.is_symlink():
                raise HTTPException(404)
            if job in jobs and name not in jobs[job].get('files', []):
                raise HTTPException(404)
        if not p.is_file() or p.is_symlink():
            raise HTTPException(404)
        return FileResponse(p,filename=name)

    return app

def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace",type=Path)
    parser.add_argument("--objectcapture-worker",type=Path,help="Path to built native executable")
    args = parser.parse_args()
    worker_path = args.objectcapture_worker or find_objectcapture_worker()
    uvicorn.run(create_app(args.workspace,worker_path),host="127.0.0.1",port=8765)

if __name__ == "__main__":
    main()
