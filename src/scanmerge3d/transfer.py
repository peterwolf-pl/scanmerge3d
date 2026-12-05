"""Authenticated TLS-only LAN ingestion with file-level resume and verified publication."""
import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
from pathlib import Path
from threading import RLock
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request, Depends
from pydantic import BaseModel, Field
from .layout import frame_directories

MAX_FILE = 32 * 1024 * 1024
MAX_FILES = 100000
MAX_SESSION = 100 * 1024**3
PATH = re.compile(r"(?:manifest\.json|(?:segment_\d{6}/)?frame_\d{8}/(?:rgb\.jpg|frame\.json|depth\.f32le|confidence\.u8|apriltags\.json))")
HASH = re.compile(r"[0-9a-f]{64}")

class FileSpec(BaseModel):
    path: str
    size: int = Field(ge=1,le=MAX_FILE)
    sha256: str

class Offer(BaseModel):
    session_id: str
    files: list[FileSpec] = Field(min_length=1,max_length=MAX_FILES)

def canonical_id(value):
    try:
        ident = str(UUID(value))
    except (ValueError,TypeError):
        raise HTTPException(400,"Invalid session UUID")
    if value.lower() != ident:
        raise HTTPException(400,"Invalid session UUID")
    return ident

def validate_offer(offer):
    ident=canonical_id(offer.session_id)
    entries={}
    total=0
    for f in offer.files:
        if not PATH.fullmatch(f.path) or not HASH.fullmatch(f.sha256) or f.path in entries:
            raise HTTPException(400,"Invalid or duplicate file path/hash")
        entries[f.path]={"size":f.size,"sha256":f.sha256}
        total+=f.size
        if total>MAX_SESSION:
            raise HTTPException(413,"Session exceeds transfer limit")
    if "manifest.json" not in entries:
        raise HTTPException(400,"Missing manifest")
    return ident,entries

def digest_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def verified(path,spec):
    return path.is_file() and not path.is_symlink() and path.stat().st_size==spec["size"] and hmac.compare_digest(digest_file(path),spec["sha256"])

def create_app(workspace,token):
    if not isinstance(token,str) or len(token)<32:
        raise ValueError("Use a random token of at least 32 characters")
    root=Path(workspace).resolve()
    captures=root/"captures"; captures.mkdir(parents=True,exist_ok=True)
    staging=captures/".incoming"; staging.mkdir(exist_ok=True)
    lock=RLock()
    app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)

    def auth(request: Request):
        expected="Bearer "+token
        provided=request.headers.get("authorization","")
        if not hmac.compare_digest(provided.encode(),expected.encode()):
            raise HTTPException(401,"Unauthorized")
        if request.headers.get("origin"):
            raise HTTPException(403,"Native clients only")

    def dirs(ident):
        return staging/ident,captures/(ident+".scanmerge")

    def load(ident):
        stage,final=dirs(ident)
        if final.exists():
            raise HTTPException(409,"Session already published")
        try:
            return stage,json.loads((stage/"offer.json").read_text())
        except FileNotFoundError:
            raise HTTPException(404,"Offer not found")

    @app.post("/v1/offer",dependencies=[Depends(auth)])
    def begin(offer: Offer):
        ident,entries=validate_offer(offer)
        with lock:
            stage,final=dirs(ident)
            if final.exists():
                # Idempotent success only if the existing capture matches this offer.
                actual={p.relative_to(final).as_posix() for p in final.rglob("*") if p.is_file()}
                if actual==set(entries) and all(verified(final/n,s) for n,s in entries.items()):
                    return {"session_id":ident,"published":True,"missing":[]}
                raise HTTPException(409,"Session UUID already published with different contents")
            stage.mkdir(exist_ok=True)
            index=stage/"offer.json"
            if index.exists():
                if json.loads(index.read_text())!=entries:
                    raise HTTPException(409,"Offer changed; use a different session UUID")
            else:
                temp=stage/(".offer-"+uuid4().hex)
                temp.write_text(json.dumps(entries,sort_keys=True))
                os.replace(temp,index)
            payload=stage/"payload"; payload.mkdir(exist_ok=True)
            missing=[name for name,spec in entries.items() if not verified(payload/name,spec)]
            return {"session_id":ident,"published":False,"missing":missing}

    @app.put("/v1/session/{session_id}/file/{name:path}",dependencies=[Depends(auth)])
    async def upload(session_id: str,name: str,request: Request):
        ident=canonical_id(session_id)
        with lock:
            stage,entries=load(ident)
            if name not in entries:
                raise HTTPException(404,"File not in offer")
            spec=entries[name]
            target=stage/"payload"/name
            if verified(target,spec):
                return {"verified":True}
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=stage/(".file-"+uuid4().hex)
        size=0; sha=hashlib.sha256()
        try:
            with temporary.open("xb") as f:
                async for chunk in request.stream():
                    size+=len(chunk)
                    if size>spec["size"]:
                        raise HTTPException(413,"File exceeds declared size")
                    sha.update(chunk);f.write(chunk)
            if size!=spec["size"] or not hmac.compare_digest(sha.hexdigest(),spec["sha256"]):
                raise HTTPException(422,"File integrity mismatch")
            with lock:
                load(ident)
                os.replace(temporary,target)
            return {"verified":True}
        finally:
            temporary.unlink(missing_ok=True)

    @app.post("/v1/session/{session_id}/publish",dependencies=[Depends(auth)])
    def publish(session_id: str):
        ident=canonical_id(session_id)
        with lock:
            stage,entries=load(ident)
            payload=stage/"payload"
            if not all(verified(payload/n,s) for n,s in entries.items()):
                raise HTTPException(409,"Session incomplete or corrupt")
            try:
                m=json.loads((payload/"manifest.json").read_text())
                if canonical_id(m["session_id"])!=ident or m.get("state")!="complete":
                    raise ValueError("Expected complete matching session")
                frames=frame_directories(payload,m)
                if not frames:
                    raise ValueError("Empty session")
                expected={"manifest.json"}
                for folder in frames:
                    prefix=folder.relative_to(payload).as_posix()
                    meta=json.loads((folder/"frame.json").read_text())
                    expected.update({prefix+"/frame.json",prefix+"/rgb.jpg"})
                    for key,name in [("depth","depth.f32le"),("confidence","confidence.u8")]:
                        raster=meta.get(key)
                        if raster is not None:
                            if raster.get("file")!=name:
                                raise ValueError("Raster filename mismatch")
                            expected.add(prefix+"/"+name)
                    if (folder/"apriltags.json").exists():
                        expected.add(prefix+"/apriltags.json")
                if expected!=set(entries):
                    raise ValueError("Incomplete or unexpected capture files")
            except (ValueError,KeyError,TypeError,OSError) as exc:
                raise HTTPException(422,str(exc))
            _,final=dirs(ident)
            payload.rename(final)
            (stage/"offer.json").unlink(missing_ok=True)
            try: stage.rmdir()
            except OSError: pass
            return {"published":True,"session_id":ident}

    return app

def main():
    import uvicorn
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace",type=Path)
    parser.add_argument("--host",default="0.0.0.0")
    parser.add_argument("--port",type=int,default=8766)
    parser.add_argument("--cert",type=Path,required=True)
    parser.add_argument("--key",type=Path,required=True)
    args=parser.parse_args()
    token=os.environ.get("SCANMERGE_TRANSFER_TOKEN")
    if not token:
        token=secrets.token_urlsafe(32)
        print("Pairing token (valid until receiver restarts): "+token,flush=True)
    uvicorn.run(create_app(args.workspace,token),host=args.host,port=args.port,
                ssl_certfile=str(args.cert),ssl_keyfile=str(args.key),access_log=False)

if __name__=="__main__":
    main()
