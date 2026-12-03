"""Depth-checked photographic vertex colors for immutable room tiles."""
import argparse
import json
import shutil
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from .capture import projection
from .glb_tiles import read_mesh,write_glb,TILE_ID
from .pointcloud import _raster
from .tiles import index_frames,visible,atomic_json,sha

def linear_rgb(rgb):
    c=np.asarray(rgb,dtype=float)/255.
    return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)

def observations(vertices,P,depth,confidence,rgb,tolerance=.03):
    """Return indices, linear RGB and scores; reject ambiguous depth edges."""
    v=np.asarray(vertices,float);P=np.asarray(P,float)
    depth=np.asarray(depth);confidence=np.asarray(confidence);rgb=np.asarray(rgb)
    if v.ndim!=2 or v.shape[1]!=3 or P.shape!=(3,4) or not np.isfinite(v).all() or not np.isfinite(P).all():
        raise ValueError("Invalid vertex projection")
    if depth.ndim!=2 or confidence.shape!=depth.shape or rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError("Invalid raster layout")
    if not .005<=tolerance<=.1: raise ValueError("Invalid depth tolerance")
    h,w=depth.shape;rh,rw=rgb.shape[:2]
    if min(h,w,rh,rw)<2: raise ValueError("Invalid raster dimensions")
    q=v@P[:,:3].T+P[:,3]; z=q[:,2]
    ids=np.flatnonzero(np.isfinite(q).all(1)&(z>=.15)&(z<=5))
    if not len(ids): return ids,np.empty((0,3)),np.empty(0)
    uv=q[ids,:2]/z[ids,None]
    dxy=(uv+.5)*[w/rw,h/rh]-.5
    ok=(uv[:,0]>=0)&(uv[:,0]<rw-1)&(uv[:,1]>=0)&(uv[:,1]<rh-1)&(dxy[:,0]>=0)&(dxy[:,0]<w-1)&(dxy[:,1]>=0)&(dxy[:,1]<h-1)
    ids,uv,dxy=ids[ok],uv[ok],dxy[ok]
    x,y=np.floor(dxy).astype(int).T
    ds=np.column_stack([depth[y,x],depth[y,x+1],depth[y+1,x],depth[y+1,x+1]])
    cs=np.column_stack([confidence[y,x],confidence[y,x+1],confidence[y+1,x],confidence[y+1,x+1]])
    ok=np.all(np.isfinite(ds)&(ds>=.15)&(ds<=5)&(cs==2),axis=1)
    # Strict agreement in all four neighboring depth samples.
    error=np.max(np.abs(ds-z[ids,None]),axis=1)
    ok &= error<=tolerance
    ids,uv,error=ids[ok],uv[ok],error[ok]
    x,y=np.floor(uv).astype(int).T
    a,b=(uv-np.column_stack([x,y])).T
    col=sum(linear_rgb(rgb[y+dy,x+dx])*weight[:,None] for dx,dy,weight in
            [(0,0,(1-a)*(1-b)),(1,0,a*(1-b)),(0,1,(1-a)*b),(1,1,a*b)])
    score=(1-error/tolerance*.75)/np.maximum(z[ids],.15)**2
    return ids,col,score

def paint(vertices,faces,frames,tolerance,chunk=65536):
    # Area-weighted normals, with an unsigned view-angle gate because source
    # winding may be inconsistent. This is not a full mesh visibility renderer.
    normals=np.zeros_like(vertices,dtype=float)
    a,b,c=vertices[faces[:,0]],vertices[faces[:,1]],vertices[faces[:,2]]
    n=np.cross(b-a,c-a)
    for i in range(3): np.add.at(normals,faces[:,i],n)
    length=np.linalg.norm(normals,axis=1)
    normals/=np.maximum(length[:,None],1e-12)
    best=np.zeros(len(vertices));colors=np.full((len(vertices),4),255,dtype=np.uint8)
    # Neutral linear gray, explicitly counted as unobserved, not inferred color.
    colors[:,:3]=128
    selected=np.full(len(vertices),-1,dtype=np.int32)
    lower=vertices.min(0);upper=vertices.max(0)
    for frame_index,(folder,m,K,T,P,w,h,snapshots) in enumerate(frames):
        if not visible(P,w,h,lower,upper,tolerance): continue
        for filename,expected in zip(("depth.f32le","confidence.u8"),snapshots):
            st=(folder/filename).stat()
            if (st.st_size,st.st_mtime_ns)!=expected: raise ValueError("Source depth changed")
        d=_raster(folder,m["depth"],"<f4","depth.f32le")
        conf=_raster(folder,m["confidence"],"u1","confidence.u8")
        image=cv2.imread(str(folder/"rgb.jpg"),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or image.shape!=(h,w,3): raise ValueError("RGB/calibration mismatch")
        rgb=image[:,:,::-1]
        sharp=float(m.get("quality",{}).get("sharpness",12))
        if not np.isfinite(sharp) or sharp<0: raise ValueError("Invalid sharpness")
        quality=max(.2,min(1.,sharp/12))
        for start in range(0,len(vertices),chunk):
            end=min(start+chunk,len(vertices))
            ids,col,score=observations(vertices[start:end],P,d,conf,rgb,tolerance)
            ids+=start
            rays=T[:3,3]-vertices[ids]
            cosine=np.abs(np.sum(normals[ids]*rays,axis=1))/np.maximum(np.linalg.norm(rays,axis=1),1e-12)
            score*=cosine**2*quality
            keep=(cosine>=.35)&(score>best[ids])
            ids=ids[keep];best[ids]=score[keep];selected[ids]=frame_index
            colors[ids,:3]=np.rint(np.clip(col[keep],0,1)*255).astype(np.uint8)
    return colors,selected

def export(source,captures,output,tolerance=.03,building="",floor="",room=""):
    source,output=Path(source).resolve(),Path(output).resolve()
    captures=[Path(p).resolve() for p in captures]
    if output.exists() or any(output==p or p in output.parents for p in [source,*captures]):
        raise ValueError("Use a new derivative output directory")
    data=json.loads((source/"tileset.json").read_text())
    if data.get("schema_version")!=1 or data.get("state")!="complete": raise ValueError("Expected complete TSDF tileset")
    if not .005<=tolerance<=.1: raise ValueError("Invalid tolerance")
    if set(p.name for p in captures)!=set(s["name"] for s in data["sources"]):
        raise ValueError("Supply the exact source capture directories")
    order={p.name:p for p in captures}
    network={"ready_for_export":True,"T_reference_session":{s["name"]:s["transform"] for s in data["sources"]}}
    frames,sources=index_frames([order[s["name"]] for s in data["sources"]],network,data["frame_step"])
    if sources!=data["sources"]: raise ValueError("Source depth/pose fingerprint differs from TSDF inputs")
    rgb_hashes=[sha(folder/"rgb.jpg") for folder,*_ in frames]
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=output.parent/("."+output.name+"-"+uuid4().hex);stage.mkdir()
    records=[];seen=set()
    try:
        for t in data["tiles"]:
            ident=t["id"]
            if not TILE_ID.fullmatch(ident) or ident in seen: raise ValueError("Invalid tile ID")
            seen.add(ident)
            if t["state"]=="empty":continue
            if t["state"]!="mesh":raise ValueError("Invalid tile state")
            p=source/ident/"mesh.ply"
            if t["uri"]!=ident+"/mesh.ply" or sha(p)!=t["sha256"]:raise ValueError("Tile checksum mismatch")
            v,f=read_mesh(p)
            if len(v)!=t["vertices"] or len(f)!=t["triangles"]:raise ValueError("Tile count mismatch")
            colors,selected=paint(v,f,frames,tolerance)
            dest=stage/(ident+"-lod0.glb")
            write_glb(dest,v,f,t["bounds_m"][0],colors)
            # -1 means no accepted image; this sidecar is independent of RGB.
            provenance=stage/(ident+"-observations.npy");np.save(provenance,selected,allow_pickle=False)
            records.append({"id":ident,"bounds_m":[v.min(0).tolist(),v.max(0).tolist()],
                            "colored_vertices":int(np.count_nonzero(selected>=0)),
                            "unobserved_vertices":int(np.count_nonzero(selected<0)),
                            "observation_uri":provenance.name,"observation_sha256":sha(provenance),
                            "levels":[{"level":0,"uri":dest.name,"bytes":dest.stat().st_size,"sha256":sha(dest),
                                       "vertices":len(v),"triangles":len(f)}]})
        if not records: raise ValueError("No mesh tiles")
        if any(sha(folder/"rgb.jpg")!=expected for (folder,*_),expected in zip(frames,rgb_hashes)):
            raise ValueError("Source RGB changed during processing")
        result={"schema_version":1,"format":"scanmerge-streaming-catalogue","reference":data["reference"],
                "coordinates":"metric reference session, Y up","scene":{"building":building,"floor":floor,"room":room},
                "source_tileset_sha256":sha(source/"tileset.json"),"voxel_m":data["voxel_m"],
                "appearance":"depth-checked linear vertex colors, no UV atlas","depth_tolerance_m":tolerance,
                "frame_index":[{"session":next(p.name for p in captures if p in folder.parents),
                                "frame":folder.name,"rgb_sha256":digest} for (folder,*_),digest in zip(frames,rgb_hashes)],
                "tiles":records}
        atomic_json(stage/"scene.json",result);stage.rename(output)
    finally:shutil.rmtree(stage,ignore_errors=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("output",type=Path);p.add_argument("captures",nargs="+",type=Path)
    p.add_argument("--depth-tolerance-mm",type=float,default=30)
    p.add_argument("--building",default="");p.add_argument("--floor",default="");p.add_argument("--room",default="")
    a=p.parse_args();r=export(a.source,a.captures,a.output,a.depth_tolerance_mm/1000,a.building,a.floor,a.room)
    print(json.dumps({"tiles":len(r["tiles"]),"colored_vertices":sum(t["colored_vertices"] for t in r["tiles"]),
                      "unobserved_vertices":sum(t["unobserved_vertices"] for t in r["tiles"])}))

if __name__=="__main__":main()
