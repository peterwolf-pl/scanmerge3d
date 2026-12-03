"""Local-only reconstruction studio. Source captures are never modified."""
import argparse
import json
from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, Response
from pydantic import BaseModel
from .capture import extract
from .layout import frame_directories
from .registration import align_tags
from .network import register_network
from .registry import Registry
from .pointcloud import export_capture
from .cad import read_plan
from .preview import sample_ply

class NetworkRequest(BaseModel):
    reference: str
    sessions: list[str]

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

def create_app(workspace):
    root = Path(workspace).resolve()
    scans = root / "captures"
    output = root / "results"
    scans.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=True)
    plans = root / "plans"
    plans.mkdir(exist_ok=True)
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

    @app.get("/studio-visual.js")
    def visual_js():
        return FileResponse(Path(__file__).parent / "studio-visual.js", media_type="application/javascript")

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
        import re
        if name not in {"target.ply","source-aligned.ply"} and not re.fullmatch(r"cloud-\d{3}\.ply",name):
            raise HTTPException(404)
        with lock:
            if job not in jobs or jobs[job]["state"] != "complete":
                raise HTTPException(404)
        p = output/job/name
        if not p.is_file():
            raise HTTPException(404)
        try:
            return Response(sample_ply(p),media_type="application/octet-stream")
        except (ValueError,OSError) as exc:
            raise HTTPException(400,str(exc))

    @app.get("/api/scans")
    def list_scans():
        result = []
        for p in sorted(scans.glob("*.scanmerge")):
            try:
                p = scan(p.name)
                m = json.loads((p / "manifest.json").read_text())
                result.append({"name":p.name,"label":m.get("label"),"frames":len(frame_directories(p,m)),
                               "state":m.get("state"),"lidar":m.get("lidar_enabled")})
            except (ValueError, OSError, TypeError) as e:
                result.append({"name":p.name,"error":str(e)})
        return result

    def update(job, **values):
        with lock:
            jobs[job].update(values)

    def run(job, pair):
        folder = output / job
        try:
            update(job, state="running", stage="Extracting AprilTags")
            a, b = scan(pair.source), scan(pair.target)
            registry = load_registry()
            source, target = extract(a, registry), extract(b, registry)
            for name, result in [("source.json",source),("target.json",target)]:
                (folder/name).write_text(json.dumps(result, indent=2, allow_nan=False))
            update(job, stage="Registering scans")
            alignment = align_tags(source["corners"],target["corners"])
            (folder/"alignment.json").write_text(json.dumps(alignment,indent=2))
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

    def run_network(job, request):
        folder = output / job
        try:
            update(job,state="running",stage="Extracting markers")
            registry = load_registry()
            observations = {}
            for i,name in enumerate(request.sessions):
                update(job,stage=f"Extracting {i+1}/{len(request.sessions)}: {name}")
                data = extract(scan(name),registry)
                observations[name] = data["corners"]
                (folder/f"session-{i:03d}.json").write_text(json.dumps(data,indent=2,allow_nan=False))
            update(job,stage="Optimizing session network")
            network = register_network(observations,request.reference)
            (folder/"network.json").write_text(json.dumps(network,indent=2,allow_nan=False))
            update(job,network=network)
            if not network["ready_for_export"]:
                update(job,state="failed",stage="Network rejected; inspect diagnostics",files=["network.json"])
                return
            reports,files = {},["network.json"]
            for i,name in enumerate(request.sessions):
                update(job,stage=f"Exporting {i+1}/{len(request.sessions)}: {name}")
                filename=f"cloud-{i:03d}.ply"
                reports[name]=export_capture(scan(name),folder/filename,stride=4,
                                  alignment=network["T_reference_session"][name])
                files.append(filename)
            update(job,state="complete",stage="Finished",reports=reports,files=files)
        except Exception as e:
            update(job,state="failed",stage="Stopped",error=str(e))

    @app.post("/api/network")
    def submit_network(request: NetworkRequest):
        try:
            if not 2 <= len(request.sessions) <= 100 or len(set(request.sessions)) != len(request.sessions):
                raise ValueError("Select 2-100 distinct sessions")
            if request.reference not in request.sessions:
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

    @app.get("/api/jobs/{job}")
    def status(job: str):
        with lock:
            if job not in jobs:
                raise HTTPException(404)
            return dict(jobs[job])

    @app.get("/api/jobs/{job}/files/{name}")
    def download(job: str,name: str):
        import re
        if name not in {"source.json","target.json","alignment.json","target.ply","source-aligned.ply","network.json"} and not re.fullmatch(r"(?:cloud-\d{3}\.ply|session-\d{3}\.json)",name):
            raise HTTPException(404)
        with lock:
            if job not in jobs or jobs[job]["state"] not in ("complete","failed"):
                raise HTTPException(404)
        p = output/job/name
        if not p.is_file():
            raise HTTPException(404)
        return FileResponse(p,filename=name)

    return app

def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace",type=Path)
    args = parser.parse_args()
    uvicorn.run(create_app(args.workspace),host="127.0.0.1",port=8765)

if __name__ == "__main__":
    main()
