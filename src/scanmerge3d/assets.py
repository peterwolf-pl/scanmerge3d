"""Immutable museum asset versions, separate from room geometry."""
import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import numpy as np
from .placement import digest, place

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")

def publish(workspace, asset, landmarks, review_note, threshold_m=.015, metric=False):
    """Publish a manually reviewed, checkpoint-passing object asset version.

    Copies the model and landmark input; never modifies or replaces room data.
    A USDZ is self-contained; external-texture OBJ files are intentionally unsupported.
    """
    workspace, asset, landmarks = map(Path,(workspace,asset,landmarks))
    if asset.suffix.lower() not in {".usdz",".glb"} or not asset.is_file():
        raise ValueError("Expected self-contained USDZ or GLB")
    if not review_note.strip():
        raise ValueError("Manual review note required")
    data=json.loads(landmarks.read_text())
    obj,ref=data.get("object_id"),data.get("reference_session")
    if not isinstance(obj,str) or not ID.fullmatch(obj):
        raise ValueError("Invalid object ID")
    if not isinstance(ref,str) or Path(ref).name!=ref or not ref.endswith(".scanmerge"):
        raise ValueError("Invalid reference session name")
    capture=workspace/"captures"/ref
    if not (capture/"manifest.json").is_file() or capture.is_symlink():
        raise ValueError("Reference capture not found")
    manifest=json.loads((capture/"manifest.json").read_text())
    if not manifest.get("session_id"):
        raise ValueError("Missing reference session UUID")
    result=place(data["controls"],data["checkpoints"],threshold_m,metric=metric)
    if not result["candidate_ok"]:
        raise ValueError("Placement failed control/checkpoint gates")
    parent=workspace/"objects"/obj
    parent.mkdir(parents=True,exist_ok=True)
    version=uuid4().hex
    stage=parent/("."+version+".tmp")
    stage.mkdir()
    try:
        name="model"+asset.suffix.lower()
        model_hash=digest(asset)
        shutil.copyfile(asset,stage/name)
        if digest(stage/name)!=model_hash:
            raise ValueError("Asset changed during copy")
        # Save exactly the controls that were used, independent of later edits.
        (stage/"landmarks.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
        meta={"schema_version":1,"object_id":obj,"version":version,
              "published_at":datetime.now(timezone.utc).isoformat(),
              "reference_session":ref,"reference_session_id":manifest["session_id"],
              "asset_file":name,"asset_sha256":model_hash,
              "landmarks_sha256":digest(stage/"landmarks.json"),
              "review_note":review_note,"placement":result,
              "coordinates":"reference ARKit session, meters",
              "room_geometry_replaced":False}
        (stage/"asset.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
        stage.rename(parent/version)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    return meta

def list_assets(workspace):
    root=Path(workspace)/"objects"
    if not root.is_dir():
        return []
    result=[]
    for p in sorted(root.glob("*/*/asset.json")):
        if p.parent.name.startswith(".") or any(x.is_symlink() for x in (p,p.parent,p.parent.parent)):
            continue
        try:
            meta=json.loads(p.read_text())
            if meta["object_id"]!=p.parent.parent.name or meta["version"]!=p.parent.name:
                continue
            result.append(meta)
        except (ValueError,OSError,KeyError):
            continue
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace",type=Path)
    parser.add_argument("asset",type=Path)
    parser.add_argument("landmarks",type=Path)
    parser.add_argument("--review-note",required=True)
    parser.add_argument("--threshold-mm",type=float,default=15.)
    parser.add_argument("--metric",action="store_true")
    args=parser.parse_args()
    print(json.dumps(publish(args.workspace,args.asset,args.landmarks,args.review_note,
                             args.threshold_mm/1000,metric=args.metric),indent=2))

if __name__=="__main__":
    main()
