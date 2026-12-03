"""Local-only reconstruction studio. Source captures are never modified."""
import argparse
import json
from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from .capture import extract
from .layout import frame_directories
from .registration import align_tags
from .pointcloud import export_capture

class Pair(BaseModel):
    source: str
    target: str

def create_app(workspace):
    root = Path(workspace).resolve()
    scans = root / "captures"
    output = root / "results"
    scans.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=True)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    executor = ThreadPoolExecutor(max_workers=1)
    jobs = {}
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
            registry = json.loads((root / "measured-markers.json").read_text())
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
            if not (root/"measured-markers.json").is_file():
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

    @app.get("/api/jobs/{job}")
    def status(job: str):
        with lock:
            if job not in jobs:
                raise HTTPException(404)
            return dict(jobs[job])

    @app.get("/api/jobs/{job}/files/{name}")
    def download(job: str,name: str):
        if name not in {"source.json","target.json","alignment.json","target.ply","source-aligned.ply"}:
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
