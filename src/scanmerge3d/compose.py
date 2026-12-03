"""Create a reviewed derivative room scene without altering archival geometry."""
import argparse
import json
import re
import shutil
from pathlib import Path
from uuid import uuid4
import numpy as np
from .assets import ID
from .glb_tiles import read_mesh, TILE_ID
from .fusion import write_mesh
from .placement import place
from .tiles import atomic_json, sha

VERSION=re.compile(r"[0-9a-f]{32}")

def box_parameters(mask):
    center=np.asarray(mask["center_m"],float)
    half=np.asarray(mask["half_extents_m"],float)
    R=np.asarray(mask["rotation"],float)
    if center.shape!=(3,) or half.shape!=(3,) or R.shape!=(3,3) or not np.isfinite(np.r_[center,half,R.ravel()]).all():
        raise ValueError("Invalid oriented box")
    if np.any(half<=0) or not np.allclose(R.T@R,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(R),1,atol=1e-6):
        raise ValueError("Mask must have positive extents and a proper rotation")
    return center,half,R

def mask_mesh(vertices,faces,masks):
    """Remove only triangles fully inside one approved object box.

    Crossing triangles remain; no geometric clipping or artificial hole filling.
    """
    v=np.asarray(vertices,float);f=np.asarray(faces)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or not np.issubdtype(f.dtype,np.integer) or (len(f) and (f.min()<0 or f.max()>=len(v))):
        raise ValueError("Invalid mesh")
    removed=np.zeros(len(f),bool);counts={}
    for object_id,mask in masks:
        c,h,R=box_parameters(mask)
        inside=np.all(np.abs((v-c)@R)<h-1e-8,axis=1)
        hit=np.all(inside[f],axis=1)
        counts[object_id]=int(np.count_nonzero(hit&~removed))
        removed|=hit
    kept=f[~removed]
    used, remap=np.unique(kept.ravel(),return_inverse=True)
    return v[used],remap.reshape(-1,3),counts

def load_object(workspace, item, ref, ref_id):
    obj,version=item["object_id"],item["version"]
    if not isinstance(obj,str) or not ID.fullmatch(obj) or not isinstance(version,str) or not VERSION.fullmatch(version):
        raise ValueError("Invalid object/version")
    folder=workspace/"objects"/obj/version
    if any(p.is_symlink() for p in (workspace/"objects",folder.parent,folder)):
        raise ValueError("Symbolic link in asset path")
    meta=json.loads((folder/"asset.json").read_text())
    if meta["object_id"]!=obj or meta["version"]!=version or meta["reference_session"]!=ref or meta["reference_session_id"]!=ref_id:
        raise ValueError("Asset/reference mismatch")
    if not meta.get("review_note","").strip() or not meta["placement"].get("candidate_ok"):
        raise ValueError("Asset lacks reviewed placement")
    name=meta["asset_file"]
    if name not in ("model.glb","model.usdz"):
        raise ValueError("Invalid asset filename")
    asset=folder/name;landmarks=folder/"landmarks.json"
    if asset.is_symlink() or landmarks.is_symlink() or sha(asset)!=meta["asset_sha256"] or sha(landmarks)!=meta["landmarks_sha256"]:
        raise ValueError("Asset or landmark checksum mismatch")
    lm=json.loads(landmarks.read_text())
    if lm.get("object_id")!=obj or lm.get("reference_session")!=ref: raise ValueError("Landmark reference mismatch")
    p=meta["placement"]
    fit=place(lm["controls"],lm["checkpoints"],p["threshold_m"],metric=p["metric_scale_locked"])
    if not fit["candidate_ok"] or not np.allclose(fit["T_reference_model"],p["T_reference_model"],atol=1e-9,rtol=0):
        raise ValueError("Placement no longer passes validation")
    mask=item.get("mask")
    if mask is not None:
        if not isinstance(item.get("mask_review"),str) or not item["mask_review"].strip():
            raise ValueError("Explicit mask review required")
        box_parameters(mask)
    return asset, {"object_id":obj,"version":version,"reference_session_id":ref_id,
                   "asset_sha256":meta["asset_sha256"],"T_reference_model":fit["T_reference_model"],
                   "checkpoint_rmse_m":fit["checkpoint_rmse_m"],"asset_review":meta["review_note"],
                   "mask":mask,"mask_review":item.get("mask_review")}

def compose(workspace,source,spec,output):
    workspace,source,output=map(lambda p:Path(p).resolve(),(workspace,source,output))
    if output.exists() or output==source or source in output.parents or any((workspace/k)==output or (workspace/k) in output.parents for k in ("captures","objects")):
        raise ValueError("Use a new derivative output outside archival directories")
    data=json.loads((source/"tileset.json").read_text())
    if data.get("schema_version")!=1 or data.get("state")!="complete":
        raise ValueError("Expected complete source tiles")
    ref=data["reference"]
    refs=[s for s in data["sources"] if s["name"]==ref]
    if len(refs)!=1 or not refs[0].get("session_id"):
        raise ValueError("Source must identify reference capture UUID")
    ref_id=refs[0]["session_id"]
    if not isinstance(spec.get("review_note"),str) or not spec["review_note"].strip():
        raise ValueError("Scene review note required")
    if not isinstance(spec.get("objects"),list) or not 1<=len(spec["objects"])<=1000:
        raise ValueError("Select 1-1000 object versions")
    objects=[];seen=set()
    for item in spec["objects"]:
        asset,record=load_object(workspace,item,ref,ref_id)
        if record["object_id"] in seen: raise ValueError("Duplicate object instance")
        seen.add(record["object_id"]);objects.append((asset,record))
    masks=[(r["object_id"],r["mask"]) for _,r in objects if r["mask"] is not None]
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=output.parent/("."+output.name+"-"+uuid4().hex);stage.mkdir()
    records=[]; removed={key:0 for key,_ in masks};tile_ids=set()
    try:
        (stage/"objects").mkdir(); (stage/"room").mkdir()
        for asset,r in objects:
            folder=stage/"objects"/r["object_id"];folder.mkdir()
            dest=folder/asset.name;shutil.copyfile(asset,dest)
            if sha(dest)!=r["asset_sha256"]: raise ValueError("Asset copy checksum mismatch")
            r["uri"]=dest.relative_to(stage).as_posix()
        for tile in data["tiles"]:
            ident=tile["id"]
            if not TILE_ID.fullmatch(ident) or ident in tile_ids: raise ValueError("Invalid tile ID")
            tile_ids.add(ident)
            if tile["state"]=="empty": continue
            if tile["state"]!="mesh": raise ValueError("Invalid tile state")
            p=source/ident/"mesh.ply"
            if tile["uri"]!=ident+"/mesh.ply" or sha(p)!=tile["sha256"]: raise ValueError("Source tile checksum mismatch")
            v,f=read_mesh(p)
            if len(v)!=tile["vertices"] or len(f)!=tile["triangles"]: raise ValueError("Tile count mismatch")
            a,b,counts=mask_mesh(v,f,masks)
            for key,n in counts.items(): removed[key]+=n
            record={"id":ident,"source_triangles":len(f),"triangles":len(b),"removed":len(f)-len(b),
                    "bounds_m":tile["bounds_m"],"state":"mesh" if len(b) else "masked_empty"}
            if len(b):
                dest=stage/"room"/(ident+".ply");write_mesh(dest,a,b)
                record.update(uri=dest.relative_to(stage).as_posix(),sha256=sha(dest),vertices=len(a))
            records.append(record)
        if not records: raise ValueError("No source room geometry")
        result={"schema_version":1,"format":"scanmerge-composed-scene","reference":ref,
                "reference_session_id":ref_id,"coordinates":"metric reference session, Y up",
                "source_tileset_sha256":sha(source/"tileset.json"),"scene":spec.get("scene",{}),
                "review_note":spec["review_note"],"room_tiles":records,"objects":[r for _,r in objects],
                "removed_triangles_by_object":removed,"requires_visual_review":True}
        atomic_json(stage/"composition.json",result)
        stage.rename(output)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace",type=Path);p.add_argument("source_tiles",type=Path)
    p.add_argument("spec",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    result=compose(a.workspace,a.source_tiles,json.loads(a.spec.read_text()),a.output)
    print(json.dumps({"objects":len(result["objects"]),"room_tiles":len(result["room_tiles"]),
                      "removed":result["removed_triangles_by_object"],"requires_visual_review":True},indent=2))

if __name__=="__main__": main()
