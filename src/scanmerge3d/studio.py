"""Local-only reconstruction studio. Source captures are never modified."""
import argparse
from collections import OrderedDict
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, Response
from pydantic import BaseModel
from .appearance import export as export_colored_scene
from .assets import list_assets, publish as publish_asset
from .calibration import load_calibration, save_calibration
from .capture import extract
from .compose_scene import compose_streaming_scene
from .fusion_metal import find_objectcapture_worker, metal_capability
from .layout import frame_directories
from .lod import export_lod
from .registration import align_tags, rigid_fit, transform_points
from .network import register_network
from .registry import Registry
from .pointcloud import export_capture
from .cad import read_plan
from .preview import estimate_bounds, sample_capture, sample_capture_vertices, sample_ply
from .refine import check_tags, refine
from .quality import inspect_capture
from .scenes import NAME as SCENE_NAME, mount_scenes
from .submap_ba import optimize_submaps
from .tiles import extend_tiles, run as run_tiles, sha as file_sha

JOB_ID = re.compile(r"[0-9a-f]{32}")

class NetworkRequest(BaseModel):
    reference: str | None = None
    sessions: list[str]
    allow_assisted: bool = False
    bundle_adjust: bool = True
    base_job: str | None = None

class ReconstructRequest(BaseModel):
    sessions: list[str] = []
    scene_name: str
    voxel_mm: float = 20.0
    frame_step: int = 1
    colorize: bool = True
    appearance_mode: str = "uv"
    atlas_size: int = 1024
    mask_tags: bool = True
    harmonize: bool = True
    bundle_adjust: bool = True
    tsdf_backend: str = "auto"
    network_job: str | None = None
    base_scene: str | None = None
    building: str = ""
    floor: str = ""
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

class Pair(BaseModel):
    source: str
    target: str
    allow_assisted: bool = False
    use_icp: bool = False

class PhotoRequest(BaseModel):
    folder: str
    detail: str = "full"

class CalibrationInput(BaseModel):
    distortion: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0]
    T_rgb_depth: list[list[float]] | None = None
    device_model: str = ""
    source: str = "manual"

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
    jobs = {}
    registry_db = Registry(root / "markers.sqlite3")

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

    @app.get("/api/scans/{name}/preview")
    def capture_preview(name: str):
        try:
            p = scan(name)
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

    def run_photo(job, spec):
        folder = output / job
        try:
            update(job,state="running",stage="Apple Object Capture",progress=0)
            image_dir = photos / spec.folder
            if image_dir.is_symlink() or not image_dir.is_dir():
                raise ValueError("Photo directory no longer available")
            log_path = folder / "objectcapture.jsonl"
            finished = False
            with log_path.open("x") as log, subprocess.Popen(
                [str(worker), str(image_dir), str(folder/"model.usdz"), spec.detail],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", bufsize=1
            ) as process:
                for line in process.stdout:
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
            model = folder / "model.usdz"
            if code != 0 or not finished or not model.is_file() or model.stat().st_size == 0:
                raise RuntimeError(f"Object Capture did not complete (exit {code}); inspect local log")
            update(job,state="complete",stage="Model generated; placement not validated",
                   progress=1,files=["model.usdz","objectcapture.jsonl"])
        except Exception as e:
            update(job,state="failed",stage="Stopped",error=str(e),files=["objectcapture.jsonl"])

    @app.post("/api/photos/reconstruct")
    def submit_photo(spec: PhotoRequest):
        if not worker or not worker.is_file():
            raise HTTPException(503,"Build and configure the native Object Capture worker first")
        if spec.detail not in ("preview","medium","full","raw"):
            raise HTTPException(400,"Unsupported detail")
        p = photos / spec.folder
        if not spec.folder or Path(spec.folder).name != spec.folder or spec.folder in (".","..") or p.is_symlink() or not p.is_dir():
            raise HTTPException(400,"Invalid photo folder")
        with lock:
            if any(j["state"] in ("queued","running") for j in jobs.values()):
                raise HTTPException(409,"A reconstruction is already active")
            job=uuid4().hex
            (output/job).mkdir()
            jobs[job]={"id":job,"state":"queued","stage":"Queued","files":[]}
        executor.submit(run_photo,job,spec)
        return {"id":job}

    @app.get("/api/scans")
    def list_scans():
        result = []
        for p in sorted(scans.glob("*.scanmerge")):
            try:
                p = scan(p.name)
                m = json.loads((p / "manifest.json").read_text())
                frames = frame_directories(p, m)
                tags = set()
                has_depth = False
                for f in frames:
                    ap = f / "apriltags.json"
                    if ap.is_file() and not ap.is_symlink():
                        for d in json.loads(ap.read_text()).get("detections", []):
                            tags.add(int(d["id"]))
                    if not has_depth:
                        meta = json.loads((f / "frame.json").read_text())
                        has_depth = bool(meta.get("depth") and meta.get("confidence"))
                result.append({"name":p.name,"label":m.get("label"),"frames":len(frames),
                               "state":m.get("state"),"lidar":m.get("lidar_enabled"),
                               "has_depth":has_depth,"tags":sorted(tags)})
            except (ValueError, OSError, TypeError) as e:
                result.append({"name":p.name,"error":str(e)})
        return result

    def update(job, **values):
        with lock:
            jobs[job].update(values)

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
        sizes_sig = sorted((int(m["tag_id"]), m.get("measured_size_m")) for m in registry["markers"])
        key_payload = json.dumps({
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

    def _compute_pairwise(folder, job, source_name, target_name, allow_assisted=False, use_icp=False):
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
                if use_icp:
                    update(job, stage="Refining with conservative ICP")
                    vs = sample_capture_vertices(a, limit=35000)
                    vt = sample_capture_vertices(b, limit=35000)
                    ps = transform_points(np.asarray(alignment["T_target_source"]),
                                          np.column_stack([vs["x"], vs["y"], vs["z"]]).astype(float))
                    pt = np.column_stack([vt["x"], vt["y"], vt["z"]]).astype(float)
                    cs = np.column_stack([vs["red"], vs["green"], vs["blue"]])
                    ct = np.column_stack([vt["red"], vt["green"], vt["blue"]])
                    icp = check_tags(refine(ps, pt, max_iterations=80, src_colors=cs, tgt_colors=ct),
                                     source["corners"], target["corners"], alignment["T_target_source"])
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
            update(job, state="running", stage="Extracting AprilTags")
            a, b, alignment = _compute_pairwise(
                folder, job, pair.source, pair.target,
                allow_assisted=pair.allow_assisted, use_icp=pair.use_icp)
            update(job, stage="Exporting point clouds")
            reports = {}
            for name,p,T in [("target",b,None),("source-aligned",a,alignment["T_target_source"])]:
                reports[name] = export_capture(p,folder/(name+".ply"),stride=4,alignment=T)
            update(job,state="complete",stage="Finished",alignment=alignment,reports=reports)
        except Exception as e:
            update(job,state="failed",stage="Stopped",error=str(e))

    @app.post("/api/jobs")
    def submit(pair: Pair):
        try:
            scan(pair.source); scan(pair.target)
            if pair.source == pair.target:
                raise ValueError("Select distinct sessions")
            if not registry_db.as_capture_registry()["markers"] and not (root/"measured-markers.json").is_file():
                raise ValueError("Missing measured-markers.json in workspace")
        except ValueError as e:
            raise HTTPException(400,str(e))
        with lock:
            if any(j["state"] in ("queued","running") for j in jobs.values()):
                raise HTTPException(409,"A reconstruction is already active")
            job = uuid4().hex
            (output/job).mkdir()
            jobs[job] = {"id":job,"state":"queued","stage":"Queued"}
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

    def _compute_network(folder, job, sessions, reference, allow_assisted=False, bundle_adjust=True):
        registry = load_registry()
        observations, extracted = {}, {}
        for i, name in enumerate(sessions):
            update(job, stage=f"Extracting {i+1}/{len(sessions)}: {name}")
            data = extract_cached(scan(name), registry)
            extracted[name] = data
            observations[name] = data["corners"]
            (folder / f"session-{i:03d}.json").write_text(json.dumps(data, indent=2, allow_nan=False))
        update(job, stage="Optimizing session network")
        network = register_network(observations, reference)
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
            update(job, stage="Running submap pose-graph & bundle adjustment (removing ARKit drift)")
            ba = optimize_submaps(
                {s: scan(s) for s in network["T_reference_session"]},
                {s: np.asarray(T, float) for s, T in network["T_reference_session"].items()},
                registry,
                reference,
            )
            network["submap_corrections"] = ba["submap_corrections"]
            network["submap_metrics"] = ba["metrics"]
            network["landmarks"] = ba["landmarks"]
        (folder / "network.json").write_text(json.dumps(network, indent=2, allow_nan=False))
        if not network["ready_for_export"]:
            summary = "; ".join(
                f"{s[:8]} accepted={sorted(extracted[s]['corners'].keys())}"
                + (f" rejected={list(extracted[s]['rejected_tags'].items())[:3]}" if extracted[s]["rejected_tags"] else "")
                for s in sessions
            )
            network["diagnostic_summary"] = summary
        return network

    def _run_extend_network(folder, job, base_job, requested_sessions, allow_assisted, bundle_adjust=True):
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
        if not ready:
            network["diagnostic_summary"] = "; ".join(
                f"{s[:8]} accepted={sorted(extracted[s]['corners'].keys())}" for s in all_sessions
            )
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
            network["submap_corrections"] = ba["submap_corrections"]
            network["submap_metrics"] = ba["metrics"]
            network["landmarks"] = ba["landmarks"]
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
                _run_extend_network(folder, job, request.base_job, request.sessions, request.allow_assisted, bundle_adjust=request.bundle_adjust)
                return
            network = _compute_network(folder, job, request.sessions, request.reference,
                                       allow_assisted=request.allow_assisted, bundle_adjust=request.bundle_adjust)
            update(job,network=network)
            if not network["ready_for_export"]:
                update(job,state="failed",stage="Network rejected; inspect diagnostics",
                       error=network.get("diagnostic_summary","Disconnected sessions"),files=["network.json"])
                return
            reports,files = {},["network.json"]
            for i,name in enumerate(request.sessions):
                update(job,stage=f"Exporting {i+1}/{len(request.sessions)}: {name}")
                filename=f"cloud-{i:03d}.ply"
                reports[name]=export_capture(scan(name),folder/filename,stride=4,
                                  alignment=network["T_reference_session"][name],
                                  submap_corrections=network.get("submap_corrections",{}).get(name))
                files.append(filename)
            update(job,state="complete",stage="Finished",reports=reports,files=files)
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
            jobs[job]={"id":job,"state":"queued","stage":"Queued","files":[]}
        executor.submit(run_network,job,request)
        return {"id":job}

    def _load_alignment_as_network(job_id):
        net_path = output / job_id / "network.json"
        align_path = output / job_id / "alignment.json"
        if net_path.is_file() and not net_path.is_symlink():
            net = json.loads(net_path.read_text())
            if not net.get("ready_for_export"):
                raise ValueError("Network alignment is not approved for export")
            return net
        if align_path.is_file() and not align_path.is_symlink():
            al = json.loads(align_path.read_text())
            if "source" not in al or "target" not in al or "T_target_source" not in al:
                raise ValueError("Pairwise alignment missing session identifiers")
            return {
                "ready_for_export": True,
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
        tiles_root = root / "tiles"
        if tiles_root.is_dir():
            for p in tiles_root.iterdir():
                ts = p / "tileset.json"
                if p.is_dir() and not p.is_symlink() and ts.is_file() and file_sha(ts) == target_sha:
                    return base_scene_dir, p
        raise ValueError("Base scene does not have matching TSDF tiles on disk")

    def run_reconstruct(job, req, network, base_info=None):
        folder = output / job
        try:
            captures = [scan(name) for name in req.sessions]
            if len(req.sessions) > 1 and network is None:
                update(job, state="running", stage="Aligning sessions before reconstruction")
                if len(req.sessions) == 2:
                    _, _, al = _compute_pairwise(
                        folder, job, req.sessions[1], req.sessions[0], allow_assisted=True)
                    network = {
                        "ready_for_export": True,
                        "reference": req.sessions[0],
                        "T_reference_session": {
                            req.sessions[0]: np.eye(4).tolist(),
                            req.sessions[1]: al["T_target_source"],
                        },
                    }
                else:
                    network = _compute_network(folder, job, req.sessions, req.sessions[0],
                                               allow_assisted=True, bundle_adjust=req.bundle_adjust)
                    if not network["ready_for_export"]:
                        raise ValueError("Multi-session network rejected: " + network.get("diagnostic_summary", "inspect network.json"))
            elif len(req.sessions) == 1 and network is None and req.bundle_adjust:
                update(job, state="running", stage="Optimizing intra-session submaps (removing ARKit drift)")
                ba = optimize_submaps(
                    {req.sessions[0]: captures[0]},
                    {req.sessions[0]: np.eye(4)},
                    registry_db.as_capture_registry(),
                    req.sessions[0],
                )
                if ba["metrics"].get("free_submaps", 0) > 0:
                    network = {
                        "ready_for_export": True,
                        "reference": req.sessions[0],
                        "T_reference_session": {req.sessions[0]: np.eye(4).tolist()},
                        "submap_corrections": ba["submap_corrections"],
                        "submap_metrics": ba["metrics"],
                    }
            alignments = None if network is None else network["T_reference_session"]
            update(job, state="running", stage="Computing metric bounds")
            bounds = req.bounds if req.bounds is not None else estimate_bounds(captures, alignments)
            tiles_dir = root / "tiles" / f"{req.scene_name}-{job[:8]}"
            scene_dir = root / "scenes" / req.scene_name
            base_scene_dir, base_tiles_dir = base_info if base_info else (None, None)
            cb = lambda done, total, msg: update(job, stage=msg, progress=round(done / max(1, total), 3))
            if base_tiles_dir is not None:
                update(job, stage=f"Incrementally extending TSDF tiles from {base_scene_dir.name}")
                tiles_res = extend_tiles(base_tiles_dir, captures, tiles_dir, bounds=bounds, network=network, progress=cb, backend=req.tsdf_backend)
            else:
                update(job, stage=f"Integrating TSDF tiles ({req.voxel_mm:g} mm)")
                tiles_res = run_tiles(captures, tiles_dir, bounds, voxel=req.voxel_mm / 1000.0,
                                      network=network, frame_step=req.frame_step, progress=cb, backend=req.tsdf_backend)
            mode = "none" if not req.colorize else req.appearance_mode
            if mode in ("uv", "vertex"):
                msg = ("Baking photographic UV textures & exporting GLB scene"
                       if mode == "uv" else "Projecting photographic vertex colors & exporting GLB scene")
                update(job, stage=msg)
                scene_res = export_colored_scene(
                    tiles_dir, captures, scene_dir,
                    building=req.building, floor=req.floor, room=req.room,
                    base_scene=base_scene_dir, base_tiles=base_tiles_dir, progress=cb,
                    mode=mode, atlas_size=req.atlas_size, mask_tags=req.mask_tags, harmonize=req.harmonize,
                )
            else:
                update(job, stage="Generating LOD GLB streaming scene")
                scene_res = export_lod(tiles_dir, scene_dir,
                                       building=req.building, floor=req.floor, room=req.room,
                                       base_scene=base_scene_dir, base_tiles=base_tiles_dir)
            (scene_dir / "studio-tiles.json").write_text(json.dumps({"tiles_dir": tiles_dir.name}))
            update(job, state="complete", stage="Finished", progress=1.0,
                   scene_name=req.scene_name,
                   triangles=tiles_res["triangles"],
                   tiles=len(scene_res["tiles"]),
                   reused_tiles=tiles_res.get("reused_tiles"),
                   recomputed_tiles=tiles_res.get("recomputed_tiles"),
                   bounds=bounds)
        except Exception as e:
            update(job, state="failed", stage="Stopped", error=str(e))

    @app.post("/api/reconstruct")
    def submit_reconstruct(req: ReconstructRequest):
        try:
            if not SCENE_NAME.fullmatch(req.scene_name):
                raise ValueError("Invalid scene name")
            if not 5.0 <= req.voxel_mm <= 100.0:
                raise ValueError("Voxel spacing must be 5-100 mm")
            if not 1 <= req.frame_step <= 10:
                raise ValueError("Frame step must be 1-10")
            if req.appearance_mode not in ("uv", "vertex", "none"):
                raise ValueError("Invalid appearance mode")
            if req.tsdf_backend not in ("auto", "metal", "cpu"):
                raise ValueError("Invalid TSDF backend")
            if not 128 <= int(req.atlas_size) <= 4096:
                raise ValueError("Atlas size must be 128-4096")
            scene_dir = root / "scenes" / req.scene_name
            if scene_dir.exists():
                raise ValueError("Scene name already exists; choose a new scene name")
            network = None
            if req.network_job:
                if not JOB_ID.fullmatch(req.network_job):
                    raise ValueError("Invalid alignment job ID")
                network = _load_alignment_as_network(req.network_job)
                if not req.sessions:
                    req.sessions = list(network["T_reference_session"].keys())
            if not req.sessions or len(set(req.sessions)) != len(req.sessions):
                raise ValueError("Select one or more distinct sessions (or pick an alignment job)")
            base_info = None
            if req.base_scene:
                base_scene_dir, base_tiles_dir = _find_base_tiles(req.base_scene)
                base_info = (base_scene_dir, base_tiles_dir)
                base_sources = [s["name"] for s in json.loads((base_tiles_dir / "tileset.json").read_text())["sources"]]
                for bname in base_sources:
                    if bname not in req.sessions:
                        req.sessions.append(bname)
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
                        raise ValueError("Alignment does not cover all selected sessions")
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
            jobs[job] = {"id": job, "state": "queued", "stage": "Queued", "scene_name": req.scene_name}
        executor.submit(run_reconstruct, job, req, network, base_info)
        return {"id": job}

    @app.get("/api/jobs/{job}")
    def status(job: str):
        with lock:
            if job not in jobs:
                raise HTTPException(404)
            return dict(jobs[job])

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
