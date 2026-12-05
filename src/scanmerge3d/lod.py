"""Approximate preview LODs, preserving tile-boundary vertex positions."""
import argparse
import json
import shutil
from pathlib import Path
from uuid import uuid4
import numpy as np
from .glb_tiles import read_mesh, write_glb, TILE_ID
from .tiles import atomic_json, sha


def simplify(vertices, faces, bounds, spacing):
    v=np.asarray(vertices,float); f=np.asarray(faces)
    b=np.asarray(bounds,float)
    if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid vertices")
    if f.ndim!=2 or f.shape[1]!=3 or not len(f) or not np.issubdtype(f.dtype,np.integer) or f.min()<0 or f.max()>=len(v):
        raise ValueError("Invalid faces")
    if b.shape!=(2,3) or not np.isfinite(b).all() or np.any(b[1]<=b[0]) or not np.isfinite(spacing) or spacing<=0:
        raise ValueError("Invalid bounds/spacing")
    # Keep a full clustering-cell band at every tile boundary, including
    # vertices outside nominal ownership bounds. Do not move these vertices.
    protected=np.any((v<=b[0]+spacing)|(v>=b[1]-spacing),axis=1)
    fixed=np.flatnonzero(protected)
    free=np.flatnonzero(~protected)
    mapping=np.empty(len(v),dtype=np.int64)
    mapping[fixed]=np.arange(len(fixed))
    if len(free):
        key=np.floor((v[free]-b[0])/spacing).astype(np.int64)
        _, inverse=np.unique(key,axis=0,return_inverse=True)
        counts=np.bincount(inverse)
        means=np.column_stack([np.bincount(inverse,weights=v[free,i])/counts for i in range(3)])
        mapping[free]=inverse+len(fixed)
        merged=np.vstack([v[fixed],means])
    else:
        merged=v[fixed].copy()
    displacement=float(np.max(np.linalg.norm(v-merged[mapping],axis=1)))
    triangles=mapping[f]
    valid=(triangles[:,0]!=triangles[:,1])&(triangles[:,1]!=triangles[:,2])&(triangles[:,0]!=triangles[:,2])
    triangles=triangles[valid]
    if not len(triangles):
        return v,f.copy(),0.
    # Remove duplicate triangles irrespective of winding, keeping first orientation.
    _,first=np.unique(np.sort(triangles,axis=1),axis=0,return_index=True)
    triangles=triangles[np.sort(first)]
    a,c,d=merged[triangles[:,0]],merged[triangles[:,1]],merged[triangles[:,2]]
    triangles=triangles[np.linalg.norm(np.cross(c-a,d-a),axis=1)>1e-14]
    if not len(triangles):
        return v,f.copy(),0.
    used, remap=np.unique(triangles.ravel(),return_inverse=True)
    return merged[used],remap.reshape(-1,3),displacement


def _base_tile_lookup(base_scene, base_tiles):
    if not base_scene or not base_tiles:
        return {}
    bs, bt = Path(base_scene).resolve(), Path(base_tiles).resolve()
    s_json, t_json = bs / "scene.json", bt / "tileset.json"
    if not s_json.is_file() or not t_json.is_file():
        return {}
    sdata = json.loads(s_json.read_text())
    tdata = json.loads(t_json.read_text())
    scene_tiles = {t["id"]: t for t in sdata.get("tiles", [])}
    out = {}
    for t in tdata.get("tiles", []):
        if t.get("state") == "mesh" and t["id"] in scene_tiles:
            key = (tuple(np.rint(np.asarray(t["bounds_m"], float).ravel() * 10000).astype(int)), t["sha256"])
            out[key] = (bs, scene_tiles[t["id"]])
    return out


def export_lod(source,output,building="",floor="",room="",base_scene=None,base_tiles=None):
    source,output=Path(source).resolve(),Path(output).resolve()
    if output.exists() or source==output or source in output.parents:
        raise ValueError("Use a new scene directory outside source tiles")
    manifest=source/"tileset.json"; data=json.loads(manifest.read_text())
    if data.get("schema_version")!=1 or data.get("state")!="complete":
        raise ValueError("Expected complete ScanMerge tileset")
    voxel=float(data["voxel_m"])
    if not .003<=voxel<=.2: raise ValueError("Invalid source voxel size")
    reusable = _base_tile_lookup(base_scene, base_tiles)
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=output.parent/("."+output.name+"-"+uuid4().hex); stage.mkdir()
    records=[];seen=set()
    try:
        for t in data["tiles"]:
            ident=t["id"]
            if not TILE_ID.fullmatch(ident) or ident in seen: raise ValueError("Invalid tile ID")
            seen.add(ident)
            if t["state"]=="empty": continue
            if t["state"]!="mesh": raise ValueError("Invalid tile state")
            p=source/ident/"mesh.ply"
            if t["uri"]!=ident+"/mesh.ply" or sha(p)!=t["sha256"]: raise ValueError("Tile checksum mismatch")
            bkey = (tuple(np.rint(np.asarray(t["bounds_m"], float).ravel() * 10000).astype(int)), t["sha256"])
            if bkey in reusable:
                bs, bt_rec = reusable[bkey]
                levels = []
                copied_ok = True
                for lv in bt_rec["levels"]:
                    src_glb = bs / lv["uri"]
                    if not src_glb.is_file() or sha(src_glb) != lv["sha256"]:
                        copied_ok = False
                        break
                    dest = stage / f"{ident}-lod{lv['level']}.glb"
                    shutil.copyfile(src_glb, dest)
                    levels.append({**lv, "uri": dest.name})
                if copied_ok and levels:
                    records.append({"id": ident, "bounds_m": bt_rec["bounds_m"], "levels": levels})
                    continue
            v,f=read_mesh(p)
            if len(v)!=t["vertices"] or len(f)!=t["triangles"]: raise ValueError("Tile counts mismatch")
            bounds=np.asarray(t["bounds_m"],float)
            levels=[]
            for level,multiplier in enumerate((0,2,4,8)):
                a,b,error=(v,f,0.) if level==0 else simplify(v,f,bounds,voxel*multiplier)
                if levels and len(b)>=levels[-1]["triangles"]: continue
                dest=stage/f"{ident}-lod{level}.glb"
                write_glb(dest,a,b,bounds[0])
                levels.append({"level":level,"uri":dest.name,"bytes":dest.stat().st_size,
                               "sha256":sha(dest),"vertices":len(a),"triangles":len(b),
                               "cluster_m":voxel*multiplier,"max_vertex_displacement_m":error})
            records.append({"id":ident,"bounds_m":[v.min(0).tolist(),v.max(0).tolist()],"levels":levels})
        if not records: raise ValueError("No mesh tiles")
        result={"schema_version":1,"format":"scanmerge-streaming-catalogue",
                "reference":data["reference"],"coordinates":"metric reference session, Y up",
                "source_tileset_sha256":sha(manifest),"voxel_m":voxel,
                "scene":{"building":building,"floor":floor,"room":room},"tiles":records}
        atomic_json(stage/"scene.json",result);stage.rename(output)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--building",default="");p.add_argument("--floor",default="");p.add_argument("--room",default="")
    a=p.parse_args();r=export_lod(a.source,a.output,a.building,a.floor,a.room)
    print(json.dumps({"tiles":len(r["tiles"]),"assets":sum(len(t["levels"]) for t in r["tiles"])}))

if __name__=="__main__": main()
