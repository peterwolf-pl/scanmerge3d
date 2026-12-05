"""Read local streaming catalogues and serve only manifest-listed assets."""
import json
import re
from pathlib import Path
from fastapi import HTTPException
from fastapi.responses import FileResponse

NAME=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
ASSET=re.compile(r"(?:tile-\d+-\d+-\d+-lod[0-3]|obj-[A-Za-z0-9][A-Za-z0-9_.-]{0,95})\.glb")

def mount_scenes(app,root):
    root=Path(root)/"scenes";root.mkdir(exist_ok=True)
    def load(name):
        p=root/name
        if not NAME.fullmatch(name) or p.is_symlink() or not p.is_dir():
            raise HTTPException(404,"Unknown scene")
        try:
            manifest=p/"scene.json"
            if manifest.is_symlink(): raise ValueError("Symbolic link")
            data=json.loads(manifest.read_text())
            if data.get("format")!="scanmerge-streaming-catalogue" or data.get("schema_version")!=1:
                raise ValueError("Unsupported scene format")
            return p,data
        except (ValueError,OSError) as exc:
            raise HTTPException(400,str(exc))

    @app.get("/api/scenes")
    def list_scenes():
        out=[]
        for p in sorted(root.iterdir()):
            if not NAME.fullmatch(p.name) or not p.is_dir() or p.is_symlink(): continue
            try:
                _,m=load(p.name)
                extendable = bool((p / "studio-tiles.json").is_file() or m.get("source_tileset_sha256"))
                out.append({"name":p.name,"scene":m.get("scene",{}),"tiles":len(m["tiles"]),
                            "objects":len(m.get("objects",[])),"composed_from":m.get("composed_from"),
                            "reference":m.get("reference"),"extendable":extendable})
            except (HTTPException,KeyError,TypeError):
                continue
        return out

    @app.get("/api/scenes/{name}")
    def scene(name:str):
        return load(name)[1]

    @app.get("/api/scenes/{name}/asset/{asset}")
    def asset(name:str,asset:str):
        p,m=load(name)
        if not ASSET.fullmatch(asset): raise HTTPException(404)
        level=next((l for t in m["tiles"] for l in t["levels"] if l["uri"]==asset),None)
        if level is None:
            level=next((o for o in m.get("objects",[]) if o.get("uri")==asset),None)
        if level is None: raise HTTPException(404)
        path=p/asset
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=level["bytes"]:
            raise HTTPException(409,"Asset missing or size changed")
        return FileResponse(path,media_type="model/gltf-binary",headers={"Cache-Control":"no-store"})
