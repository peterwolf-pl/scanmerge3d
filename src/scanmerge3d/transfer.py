"""Authenticated TLS-only LAN ingestion with file-level resume and verified publication."""
import argparse
import atexit
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request, Depends
from pydantic import BaseModel, Field
from . import object_take
from .floorplan import COORDINATE_STATUS, parse_roomplan
from .layout import frame_directories

MAX_FILE = 32 * 1024 * 1024
MAX_FILES = 100000
MAX_SESSION = 100 * 1024**3
PATH = re.compile(r"(?:manifest\.json|(?:segment_\d{6}/)?frame_\d{8}/(?:rgb\.jpg|frame\.json|depth\.f32le|confidence\.u8|smoothed_depth\.f32le|smoothed_confidence\.u8|apriltags\.json))")
OBJECT_TAKE_PATH = re.compile(
    r"(?:take\.json|photos/[0-9a-f-]+/photo_\d{8}\.jpg|metadata/photo_\d{8}/(?:photo\.json|exif\.plist|depth\.f32le|confidence\.u8))"
)
HASH = re.compile(r"[0-9a-f]{64}")

class FileSpec(BaseModel):
    path: str
    size: int = Field(ge=1,le=MAX_FILE)
    sha256: str

class Offer(BaseModel):
    session_id: str
    files: list[FileSpec] = Field(min_length=1,max_length=MAX_FILES)

class RoomPlanUpload(BaseModel):
    session_id: str
    label: str = ""
    roomplan: dict


class RoomAnnotationInput(BaseModel):
    position_m: list[float] = Field(min_length=3, max_length=3)
    target_kind: str = Field(default="spot", pattern=r"^(wall|object|spot)$")
    target_id: str | None = Field(default=None, max_length=128)
    note: str = Field(default="", max_length=500)
    session_id: str | None = None

def canonical_id(value):
    try:
        ident = str(UUID(value))
    except (ValueError,TypeError):
        raise HTTPException(400,"Invalid session UUID")
    if value.lower() != ident:
        raise HTTPException(400,"Invalid session UUID")
    return ident

def validate_offer(offer, *, path_re=PATH, required_file="manifest.json"):
    ident=canonical_id(offer.session_id)
    entries={}
    total=0
    for f in offer.files:
        if not path_re.fullmatch(f.path) or not HASH.fullmatch(f.sha256) or f.path in entries:
            raise HTTPException(400,"Invalid or duplicate file path/hash")
        entries[f.path]={"size":f.size,"sha256":f.sha256}
        total+=f.size
        if total>MAX_SESSION:
            raise HTTPException(413,"Session exceeds transfer limit")
    if required_file not in entries:
        raise HTTPException(400,f"Missing {required_file.replace('.json', '')}")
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
    plans_dir=root/"plans"; plans_dir.mkdir(parents=True,exist_ok=True)
    staging=captures/".incoming"; staging.mkdir(exist_ok=True)
    obj_store=root/"object-takes"; obj_store.mkdir(parents=True,exist_ok=True)
    obj_staging=captures/".incoming-objects"; obj_staging.mkdir(exist_ok=True)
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

    def obj_dirs(ident):
        return obj_staging/ident,obj_store/ident

    def load(ident):
        stage,final=dirs(ident)
        if final.exists():
            raise HTTPException(409,"Session already published")
        try:
            return stage,json.loads((stage/"offer.json").read_text())
        except FileNotFoundError:
            raise HTTPException(404,"Offer not found")

    def load_obj(ident):
        stage,final=obj_dirs(ident)
        if final.exists():
            raise HTTPException(409,"Object take already published")
        try:
            return stage,json.loads((stage/"offer.json").read_text())
        except FileNotFoundError:
            raise HTTPException(404,"Offer not found")

    def _begin_stage(stage: Path, entries: dict) -> tuple[list[str], dict[str, int]]:
        stage.mkdir(exist_ok=True)
        index = stage / "offer.json"
        if index.exists():
            if json.loads(index.read_text()) != entries:
                raise HTTPException(409, "Offer changed; use a different session UUID")
        else:
            temp = stage / (".offer-" + uuid4().hex)
            temp.write_text(json.dumps(entries, sort_keys=True))
            os.replace(temp, index)
        payload = stage / "payload"
        payload.mkdir(exist_ok=True)
        missing = []
        partial = {}
        for name, spec in entries.items():
            if not verified(payload / name, spec):
                missing.append(name)
                part_file = payload / (name + ".part")
                if part_file.is_file() and not part_file.is_symlink():
                    psz = part_file.stat().st_size
                    if 0 < psz < spec["size"]:
                        partial[name] = int(psz)
        return missing, partial

    async def _staged_upload(ident: str, name: str, request: Request, loader):
        offset_hdr = request.headers.get("x-scanmerge-offset")
        resume_offset = int(offset_hdr) if offset_hdr and offset_hdr.isdigit() else 0
        with lock:
            stage, entries = loader(ident)
            if name not in entries:
                raise HTTPException(404, "File not in offer")
            spec = entries[name]
            target = stage / "payload" / name
            part_target = stage / "payload" / (name + ".part")
            if verified(target, spec):
                part_target.unlink(missing_ok=True)
                return {"verified": True, "resumed_from": 0}
            target.parent.mkdir(parents=True, exist_ok=True)
            if resume_offset > 0:
                if not part_target.is_file() or part_target.stat().st_size != resume_offset:
                    raise HTTPException(409, "Partial file offset mismatch")
                temporary = part_target
            else:
                part_target.unlink(missing_ok=True)
                temporary = stage / (".file-" + uuid4().hex)
        mode = "ab" if resume_offset > 0 else "xb"
        size = resume_offset
        incomplete_exit = True
        try:
            with temporary.open(mode) as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > spec["size"]:
                        raise HTTPException(413, "File exceeds declared size")
                    f.write(chunk)
            if size < spec["size"] and resume_offset >= 0 and request.headers.get("x-scanmerge-allow-partial") == "1":
                if temporary != part_target:
                    os.replace(temporary, part_target)
                incomplete_exit = False
                return {"verified": False, "partial_bytes": int(size)}
            if size != spec["size"] or not hmac.compare_digest(digest_file(temporary), spec["sha256"]):
                raise HTTPException(422, "File integrity mismatch")
            with lock:
                loader(ident)
                os.replace(temporary, target)
            incomplete_exit = False
            return {"verified": True, "resumed_from": resume_offset}
        finally:
            if incomplete_exit and temporary != part_target:
                temporary.unlink(missing_ok=True)

    @app.get("/v1/health")
    def health():
        return {"ok": True, "service": "scanmerge3d-transfer", "resumable_chunks": True}

    @app.get("/v1/sessions", dependencies=[Depends(auth)])
    def list_sessions():
        names = sorted(
            p.stem for p in captures.glob("*.scanmerge") if p.is_dir() and not p.is_symlink()
        )
        return {"sessions": names}

    @app.get("/v1/status", dependencies=[Depends(auth)])
    def receiver_status():
        published_sessions = sorted(
            p.stem for p in captures.glob("*.scanmerge") if p.is_dir() and not p.is_symlink()
        )
        pending = []
        for st_dir in sorted(staging.iterdir()):
            if not st_dir.is_dir():
                continue
            offer_file = st_dir / "offer.json"
            if not offer_file.is_file():
                continue
            try:
                entries = json.loads(offer_file.read_text())
                payload = st_dir / "payload"
                verified_bytes = sum(s["size"] for n, s in entries.items() if verified(payload / n, s))
                total_bytes = sum(s["size"] for s in entries.values())
                pending.append({
                    "session_id": st_dir.name,
                    "files_total": len(entries),
                    "verified_bytes": int(verified_bytes),
                    "total_bytes": int(total_bytes),
                })
            except (OSError, ValueError):
                continue
        return {
            "published_sessions": published_sessions,
            "pending_staging": pending,
            "roomplans": sorted(p.name for p in plans_dir.glob("*.roomplan.json") if p.is_file() and not p.is_symlink()),
            "object_takes": sorted(p.name for p in obj_store.iterdir() if p.is_dir() and not p.name.startswith(".") and not p.is_symlink()),
        }

    @app.post("/v1/offer",dependencies=[Depends(auth)])
    def begin(offer: Offer):
        ident,entries=validate_offer(offer)
        with lock:
            stage,final=dirs(ident)
            if final.exists():
                # Finder can add .DS_Store after publication. Ignore those files, not links.
                actual={p.relative_to(final).as_posix() for p in final.rglob("*")
                        if p.is_symlink() or (p.name!=".DS_Store" and p.is_file())}
                if actual==set(entries) and all(verified(final/n,s) for n,s in entries.items()):
                    return {"session_id":ident,"published":True,"missing":[]}
                raise HTTPException(409,"Session UUID already published with different contents")
            missing, partial = _begin_stage(stage, entries)
            return {"session_id":ident,"published":False,"missing":missing,"partial":partial}

    @app.put("/v1/session/{session_id}/file/{name:path}",dependencies=[Depends(auth)])
    async def upload(session_id: str,name: str,request: Request):
        ident=canonical_id(session_id)
        return await _staged_upload(ident, name, request, load)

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
                    for key,name in [
                        ("depth","depth.f32le"),
                        ("confidence","confidence.u8"),
                        ("smoothed_depth","smoothed_depth.f32le"),
                        ("smoothed_confidence","smoothed_confidence.u8"),
                    ]:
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

    @app.post("/v1/object-take/offer", dependencies=[Depends(auth)])
    def begin_object_take(offer: Offer):
        ident, entries = validate_offer(offer, path_re=OBJECT_TAKE_PATH, required_file="take.json")
        with lock:
            stage, final = obj_dirs(ident)
            if final.exists():
                src_dir = final / "source"
                actual = (
                    {
                        p.relative_to(src_dir).as_posix()
                        for p in src_dir.rglob("*")
                        if p.is_symlink() or (p.name != ".DS_Store" and p.is_file())
                    }
                    if src_dir.is_dir()
                    else set()
                )
                if actual == set(entries) and all(verified(src_dir / n, s) for n, s in entries.items()):
                    return {"session_id": ident, "published": True, "missing": []}
                raise HTTPException(409, "Object take UUID already published with different contents")
            missing, partial = _begin_stage(stage, entries)
            return {"session_id": ident, "published": False, "missing": missing, "partial": partial}

    @app.put("/v1/object-take/{session_id}/file/{name:path}", dependencies=[Depends(auth)])
    async def upload_object_take_file(session_id: str, name: str, request: Request):
        ident = canonical_id(session_id)
        return await _staged_upload(ident, name, request, load_obj)

    @app.post("/v1/object-take/{session_id}/publish", dependencies=[Depends(auth)])
    def publish_object_take(session_id: str):
        ident = canonical_id(session_id)
        with lock:
            stage, entries = load_obj(ident)
            payload = stage / "payload"
            if not all(verified(payload / n, s) for n, s in entries.items()):
                raise HTTPException(409, "Object take incomplete or corrupt")
            try:
                t = json.loads((payload / "take.json").read_text())
                if canonical_id(t["session_id"]) != ident or t.get("state") not in ("finished", "partial"):
                    raise ValueError("Expected finalized matching object take")
                summary = object_take.import_take(payload, root)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                raise HTTPException(422, str(exc))
            shutil.rmtree(stage, ignore_errors=True)
            return {"published": True, "session_id": ident, "count": summary["count"]}

    @app.get("/v1/roomplans", dependencies=[Depends(auth)])
    def list_roomplans():
        if not plans_dir.is_dir() or plans_dir.is_symlink():
            return {"roomplans": []}
        return {"roomplans": sorted(p.name for p in plans_dir.glob("*.roomplan.json") if p.is_file() and not p.is_symlink())}

    @app.post("/v1/roomplan", dependencies=[Depends(auth)])
    def upload_roomplan(body: RoomPlanUpload):
        ident = canonical_id(body.session_id)
        try:
            parsed = parse_roomplan(body.roomplan)
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(422, f"Invalid RoomPlan payload: {exc}")
        if not parsed["walls"]:
            raise HTTPException(422, "RoomPlan payload contains no walls")
        raw_bytes = json.dumps(body.roomplan, indent=2).encode("utf-8")
        if len(raw_bytes) > 16 * 1024 * 1024:
            raise HTTPException(413, "RoomPlan payload exceeds 16 MB limit")
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", (body.label or "roomplan").strip()).strip("-.") or "roomplan"
        dest = plans_dir / f"{slug[:40]}-{ident[:8]}.roomplan.json"
        with lock:
            if plans_dir.is_symlink():
                raise HTTPException(409, "Invalid plans directory")
            plans_dir.mkdir(parents=True, exist_ok=True)
            if dest.is_symlink():
                raise HTTPException(409, "Invalid destination path")
            if dest.exists():
                if dest.read_bytes() == raw_bytes:
                    return {"published": True, "session_id": ident, "file": dest.name}
                raise HTTPException(409, "RoomPlan UUID already published with different contents")
            tmp = plans_dir / f".roomplan-{uuid4().hex}.tmp"
            try:
                tmp.write_bytes(raw_bytes)
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
        return {"published": True, "session_id": ident, "file": dest.name}

    def _resolve_geometry(name: str):
        if Path(name).name != name:
            raise HTTPException(400, "Invalid geometry filename")
        p = plans_dir / name
        if p.is_symlink() or not p.is_file():
            raise HTTPException(404, "Room geometry not found")
        if name.endswith(".plan.json"):
            return name[:-len(".plan.json")], "plan", p
        if name.endswith(".roomplan.json"):
            return name[:-len(".roomplan.json")], "roomplan", p
        raise HTTPException(400, "Unsupported geometry extension")

    def _annotations_file(stem: str) -> Path:
        return plans_dir / f"{stem}.annotations.json"

    def _load_annotations(stem: str) -> list[dict]:
        ap = _annotations_file(stem)
        if ap.is_symlink() or not ap.is_file():
            return []
        try:
            data = json.loads(ap.read_text("utf-8"))
            items = data.get("items") if isinstance(data, dict) else []
            return items if isinstance(items, list) else []
        except (ValueError, OSError):
            return []

    @app.get("/v1/room-geometries", dependencies=[Depends(auth)])
    def list_room_geometries():
        if not plans_dir.is_dir() or plans_dir.is_symlink():
            return {"geometries": []}
        items = []
        for pattern, kind, suffix in (("*.plan.json", "plan", ".plan.json"), ("*.roomplan.json", "roomplan", ".roomplan.json")):
            for p in sorted(plans_dir.glob(pattern)):
                if p.is_symlink() or not p.is_file():
                    continue
                stem = p.name[:-len(suffix)]
                try:
                    raw = json.loads(p.read_text("utf-8"))
                    data = raw if kind == "plan" else parse_roomplan(raw)
                    walls = data.get("walls") or []
                    objs = data.get("objects") or []
                except (ValueError, KeyError, TypeError, OSError):
                    continue
                if not walls:
                    continue
                items.append({
                    "name": p.name,
                    "stem": stem,
                    "kind": kind,
                    "wall_count": len(walls),
                    "object_count": len(objs),
                    "annotation_count": len(_load_annotations(stem)),
                })
        return {"geometries": items}

    def _load_plan_apriltags(data: dict) -> list[dict]:
        tags_out = []
        seen_ids = set()
        db_path = root / "markers.sqlite3"
        if db_path.is_file() and not db_path.is_symlink():
            try:
                from .registry import Registry
                for row in Registry(db_path).list():
                    if row.get("x_m") is not None and row.get("y_m") is not None and row.get("z_m") is not None:
                        tid = int(row["tag_id"])
                        seen_ids.add(tid)
                        tags_out.append({
                            "tag_id": tid,
                            "center_m": [float(row["x_m"]), float(row["y_m"]), float(row["z_m"])],
                            "measured_size_m": float(row["measured_size_m"]),
                        })
            except (ValueError, OSError):
                pass
        meta = data.get("metadata") or {}
        cap_name = meta.get("capture")
        cache_dir = root / "results" / ".extract-cache"
        if isinstance(cap_name, str) and cap_name and cache_dir.is_dir():
            import numpy as np
            T_raw = meta.get("T_scene_reference")
            T = np.asarray(T_raw, dtype=float) if isinstance(T_raw, list) and len(T_raw) == 4 else np.eye(4)
            for cf in sorted(cache_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    cached = json.loads(cf.read_text("utf-8"))
                except (ValueError, OSError):
                    continue
                if cached.get("capture") != cap_name:
                    continue
                for tid_str, corners in (cached.get("corners") or {}).items():
                    try:
                        tid = int(tid_str)
                        if tid in seen_ids or len(corners) != 4:
                            continue
                        c = np.mean(np.asarray(corners, dtype=float), axis=0)
                        c_plan = (T[:3, :3] @ c + T[:3, 3]).tolist()
                        seen_ids.add(tid)
                        tags_out.append({"tag_id": tid, "center_m": [float(v) for v in c_plan], "measured_size_m": None})
                    except (ValueError, TypeError):
                        continue
                break
        return sorted(tags_out, key=lambda x: x["tag_id"])

    @app.get("/v1/room-geometry/{name}", dependencies=[Depends(auth)])
    def get_room_geometry(name: str):
        stem, kind, p = _resolve_geometry(name)
        try:
            raw = json.loads(p.read_text("utf-8"))
            data = raw if kind == "plan" else parse_roomplan(raw)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(422, f"Unreadable room geometry: {exc}")
        return {
            **data,
            "name": p.name,
            "stem": stem,
            "kind": kind,
            "units": "m",
            "coordinate_status": COORDINATE_STATUS,
            "apriltags": _load_plan_apriltags(data),
            "annotations": _load_annotations(stem),
        }

    @app.post("/v1/room-geometry/{name}/annotations", dependencies=[Depends(auth)])
    def add_room_annotation(name: str, body: RoomAnnotationInput):
        stem, _, _ = _resolve_geometry(name)
        if not all(isinstance(v, (int, float)) and abs(v) <= 10000 and v == v for v in body.position_m):
            raise HTTPException(422, "Annotation position must contain finite meter coordinates")
        sess = canonical_id(body.session_id) if body.session_id else None
        record = {
            "id": uuid4().hex[:12],
            "position_m": [float(v) for v in body.position_m],
            "target_kind": body.target_kind,
            "target_id": body.target_id,
            "note": body.note.strip(),
            "session_id": sess,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with lock:
            if plans_dir.is_symlink():
                raise HTTPException(409, "Invalid plans directory")
            plans_dir.mkdir(parents=True, exist_ok=True)
            ap = _annotations_file(stem)
            if ap.is_symlink():
                raise HTTPException(409, "Invalid annotations path")
            items = _load_annotations(stem)
            items.append(record)
            payload = {"schema_version": 1, "plan": name, "units": "m", "items": items}
            tmp = plans_dir / f".ann-{uuid4().hex}.tmp"
            try:
                tmp.write_text(json.dumps(payload, indent=2), "utf-8")
                os.replace(tmp, ap)
            finally:
                tmp.unlink(missing_ok=True)
        return {"saved": True, "annotation": record, "count": len(items)}

    return app

def default_state_dir():
    return Path.home() / ".scanmerge3d"

def local_network_endpoints():
    hostname = None
    if sys.platform == "darwin":
        res = subprocess.run(
            ["scutil", "--get", "LocalHostName"],
            capture_output=True, text=True, check=False
        )
        if res.returncode == 0 and res.stdout.strip():
            hostname = f"{res.stdout.strip()}.local"
    if not hostname:
        raw = socket.gethostname()
        hostname = raw if raw.endswith(".local") else f"{raw}.local"
    ips = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass
    if sys.platform == "darwin":
        res = subprocess.run(["ifconfig"], capture_output=True, text=True, check=False)
        if res.returncode == 0:
            for match in re.finditer(r"^\s*inet\s+(\d+\.\d+\.\d+\.\d+)\s", res.stdout, re.M):
                ip = match.group(1)
                if not ip.startswith("127.") and not ip.startswith("169.254."):
                    ips.add(ip)
    return hostname, sorted(ips)

def load_or_create_token(state_dir: Path):
    env_token = os.environ.get("SCANMERGE_TRANSFER_TOKEN")
    if env_token and len(env_token) >= 32:
        return env_token, False
    state_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(state_dir, 0o700)
    token_path = state_dir / "transfer.token"
    if token_path.is_file():
        existing = token_path.read_text().strip()
        if len(existing) >= 32:
            os.chmod(token_path, 0o600)
            return existing, False
    token = secrets.token_urlsafe(32)
    token_path.write_text(token + "\n")
    os.chmod(token_path, 0o600)
    return token, True

def _cert_covers(cert_path: Path, dns_names: list[str], ip_addrs: list[str]) -> bool:
    if not cert_path.is_file():
        return False
    res = subprocess.run(
        ["openssl", "x509", "-in", str(cert_path), "-noout", "-text"],
        capture_output=True, text=True, check=False
    )
    if res.returncode != 0:
        return False
    text = res.stdout
    for d in dns_names:
        if f"DNS:{d}" not in text:
            return False
    for ip in ip_addrs:
        if f"IP Address:{ip}" not in text:
            return False
    return True

def ensure_auto_tls(state_dir: Path, dns_names: list[str], ip_addrs: list[str]):
    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("openssl is required for --auto-tls")
    tls_dir = state_dir / "tls"
    tls_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(state_dir, 0o700)
    os.chmod(tls_dir, 0o700)
    ca_key = tls_dir / "ca-key.pem"
    ca_cert = tls_dir / "ca-cert.pem"
    ca_cer = state_dir / "ScanMerge3D-Local-CA.cer"
    if not (ca_key.is_file() and ca_cert.is_file()):
        subprocess.run(
            [openssl, "genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", str(ca_key)],
            check=True, capture_output=True
        )
        os.chmod(ca_key, 0o600)
        ca_cnf = tls_dir / "ca.cnf"
        ca_cnf.write_text(
            "[req]\n"
            "distinguished_name = dn\n"
            "x509_extensions = v3_ca\n"
            "prompt = no\n"
            "[dn]\n"
            f"CN = ScanMerge3D Local CA ({dns_names[0]})\n"
            "O = ScanMerge3D Local\n"
            "[v3_ca]\n"
            "basicConstraints = critical, CA:TRUE, pathlen:0\n"
            "keyUsage = critical, keyCertSign, cRLSign\n"
            "subjectKeyIdentifier = hash\n"
        )
        subprocess.run(
            [openssl, "req", "-x509", "-new", "-key", str(ca_key), "-sha256", "-days", "825",
             "-config", str(ca_cnf), "-out", str(ca_cert)],
            check=True, capture_output=True
        )
    if not ca_cer.is_file():
        subprocess.run(
            [openssl, "x509", "-in", str(ca_cert), "-outform", "DER", "-out", str(ca_cer)],
            check=True, capture_output=True
        )
    srv_key = tls_dir / "server-key.pem"
    srv_cert = tls_dir / "server-cert.pem"
    if not (srv_key.is_file() and _cert_covers(srv_cert, dns_names, ip_addrs)):
        if not srv_key.is_file():
            subprocess.run(
                [openssl, "genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", str(srv_key)],
                check=True, capture_output=True
            )
            os.chmod(srv_key, 0o600)
        srv_cnf = tls_dir / "server.cnf"
        san_lines = [f"DNS.{i+1} = {name}" for i, name in enumerate(dns_names)]
        san_lines.extend(f"IP.{i+1} = {ip}" for i, ip in enumerate(ip_addrs))
        srv_cnf.write_text(
            "[req]\n"
            "distinguished_name = dn\n"
            "req_extensions = v3_req\n"
            "prompt = no\n"
            "[dn]\n"
            f"CN = {dns_names[0]}\n"
            "[v3_req]\n"
            "basicConstraints = CA:FALSE\n"
            "keyUsage = critical, digitalSignature\n"
            "extendedKeyUsage = serverAuth\n"
            "subjectAltName = @alt_names\n"
            "[alt_names]\n"
            + "\n".join(san_lines) + "\n"
        )
        srv_csr = tls_dir / "server.csr"
        subprocess.run(
            [openssl, "req", "-new", "-key", str(srv_key), "-config", str(srv_cnf), "-out", str(srv_csr)],
            check=True, capture_output=True
        )
        subprocess.run(
            [openssl, "x509", "-req", "-in", str(srv_csr), "-CA", str(ca_cert), "-CAkey", str(ca_key),
             "-CAcreateserial", "-out", str(srv_cert), "-days", "365", "-sha256",
             "-extfile", str(srv_cnf), "-extensions", "v3_req"],
            check=True, capture_output=True
        )
        srv_csr.unlink(missing_ok=True)
    return srv_cert, srv_key, ca_cer

def start_bonjour_advertisement(service_name: str, port: int, hostname: str, ips: list[str]):
    if sys.platform != "darwin":
        return None
    dns_sd = shutil.which("dns-sd") or ("/usr/bin/dns-sd" if Path("/usr/bin/dns-sd").is_file() else None)
    if not dns_sd:
        return None
    cmd = [
        dns_sd, "-R", service_name, "_scanmerge._tcp", "local", str(port),
        f"host={hostname}", f"port={port}", "path=/"
    ]
    if ips:
        cmd.append(f"ip={ips[0]}")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    def _cleanup():
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
    atexit.register(_cleanup)
    return proc

def main():
    import uvicorn
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace",type=Path)
    parser.add_argument("--host",default="0.0.0.0")
    parser.add_argument("--port",type=int,default=8766)
    parser.add_argument("--cert",type=Path)
    parser.add_argument("--key",type=Path)
    parser.add_argument("--auto-tls",action="store_true",
                        help="Generate/reuse local CA & SAN cert in --state-dir")
    parser.add_argument("--state-dir",type=Path,default=default_state_dir())
    parser.add_argument("--no-bonjour",action="store_true",
                        help="Disable mDNS/Bonjour _scanmerge._tcp advertisement")
    args=parser.parse_args()

    if bool(args.cert) != bool(args.key):
        parser.error("Provide both --cert and --key, or use --auto-tls")
    use_auto_tls = args.auto_tls or (args.cert is None and args.key is None)

    hostname, ips = local_network_endpoints()
    state_dir = args.state_dir.expanduser().resolve()
    ca_cer = None
    if use_auto_tls:
        dns_names = list(dict.fromkeys([hostname, hostname.lower(), "localhost"]))
        ip_addrs = list(dict.fromkeys([*ips, "127.0.0.1"]))
        cert_path, key_path, ca_cer = ensure_auto_tls(state_dir, dns_names, ip_addrs)
    else:
        cert_path, key_path = args.cert, args.key

    token, created = load_or_create_token(state_dir)
    if created:
        print("Generated pairing token in " + str(state_dir / "transfer.token"), flush=True)

    meta = {
        "pid": os.getpid(),
        "port": args.port,
        "hostname": hostname,
        "ips": ips,
        "endpoint": f"https://{hostname}:{args.port}",
        "fallback_endpoint": f"https://{ips[0]}:{args.port}" if ips else None,
        "ca_cer": str(ca_cer) if ca_cer else None,
        "cert": str(cert_path),
    }
    state_dir.mkdir(parents=True, exist_ok=True)
    meta_path = state_dir / "transfer.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    if not args.no_bonjour:
        start_bonjour_advertisement(hostname.removesuffix(".local"), args.port, hostname, ips)

    print(f"ScanMerge3D LAN receiver ready at {meta['endpoint']}" +
          (f" (or {meta['fallback_endpoint']})" if meta["fallback_endpoint"] else ""), flush=True)
    uvicorn.run(create_app(args.workspace,token),host=args.host,port=args.port,
                ssl_certfile=str(cert_path),ssl_keyfile=str(key_path),access_log=False)

if __name__=="__main__":
    main()
