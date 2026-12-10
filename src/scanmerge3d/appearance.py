"""Depth-checked photographic vertex colors for immutable room tiles."""
from collections import OrderedDict
import argparse
import json
import shutil
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from .calibration import depth_intrinsics, undistort_image
from .capture import projection
from .glb_tiles import read_mesh,write_glb,TILE_ID
from .pointcloud import _raster
from .spatial_index import index_frames_to_aabbs
from .tiles import index_frames,visible,atomic_json,sha
from .uv_texture import (
    BakingCancelledError,
    BoundedFrameCache,
    build_uv_atlas,
    bake_atlas,
    export_ktx2_texture,
    normalize_tag_mask_mode,
    schedule_atlas_config,
)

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

_DISTORT_MAPS={}

def _load_frame_data(folder,m,w,h,snapshots,cache=None,max_cached=48):
    for filename,expected in zip(("depth.f32le","confidence.u8"),snapshots):
        st=(folder/filename).stat()
        if (st.st_size,st.st_mtime_ns)!=expected: raise ValueError("Source depth changed")
    if isinstance(cache, BoundedFrameCache):
        hit = cache.get(folder)
        if hit is not None:
            return hit
    elif cache is not None and folder in cache:
        cache.move_to_end(folder)
        return cache[folder]
    d=_raster(folder,m["depth"],"<f4","depth.f32le")
    conf=_raster(folder,m["confidence"],"u1","confidence.u8")
    image=cv2.imread(str(folder/"rgb.jpg"),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape!=(h,w,3): raise ValueError("RGB/calibration mismatch")
    dist=m.get("_distortion")
    if dist is not None:
        image=undistort_image(image,m["intrinsics"],dist,_DISTORT_MAPS,cv2.INTER_LINEAR)
        Kd=depth_intrinsics(m["intrinsics"],(w,h),(d.shape[1],d.shape[0]))
        d=undistort_image(d,Kd,dist,_DISTORT_MAPS,cv2.INTER_NEAREST)
        conf=undistort_image(conf,Kd,dist,_DISTORT_MAPS,cv2.INTER_NEAREST)
    rgb=image[:,:,::-1]
    if isinstance(cache, BoundedFrameCache):
        cache.put(folder, (d, conf, rgb))
    elif cache is not None:
        cache[folder]=(d,conf,rgb)
        if len(cache)>max_cached:
            cache.popitem(last=False)
    return d,conf,rgb


def paint(vertices,faces,frames,tolerance,chunk=65536,cache=None):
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
        d,conf,rgb=_load_frame_data(folder,m,w,h,snapshots,cache)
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

def export(source,captures,output,tolerance=.03,building="",floor="",room="",base_scene=None,base_tiles=None,progress=None,mode="vertex",atlas_size=1024,mask_tags=True,harmonize=True,*,tag_mask_mode=None,block_size=256,white_balance=True,multi_band=False,compress_ktx2=False,checkpoint_dir=None,cancel_event=None,validated_bounded_baking=False,allow_8192=False):
    if mode not in ("vertex","uv"):
        raise ValueError("Invalid appearance mode; expected 'vertex' or 'uv'")
    eff_mask_mode = normalize_tag_mask_mode(tag_mask_mode, mask_tags=mask_tags)
    sched = None
    if mode=="uv":
        sched = schedule_atlas_config(
            int(atlas_size), int(block_size),
            validated_bounded_baking=validated_bounded_baking, allow_8192=allow_8192,
        )
        atlas_size = sched["atlas_size"]
        block_size = sched["block_size"]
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
    network={"ready_for_export":True,"reference":data["reference"],
             "T_reference_session":{s["name"]:s["transform"] for s in data["sources"]},
             "submap_corrections":{s["name"]:s["submap_corrections"] for s in data["sources"] if "submap_corrections" in s}}
    frames,sources=index_frames([order[s["name"]] for s in data["sources"]],network,data["frame_step"])
    if sources!=data["sources"]: raise ValueError("Source depth/pose fingerprint differs from TSDF inputs")
    rgb_hashes=[sha(folder/"rgb.jpg") for folder,*_ in frames]
    frame_index=[{"session":next(p.name for p in captures if p in folder.parents),
                  "frame":folder.name,"rgb_sha256":digest} for (folder,*_),digest in zip(frames,rgb_hashes)]
    reusable={}
    new_frames=frames
    if base_scene and base_tiles:
        bs,bt=Path(base_scene).resolve(),Path(base_tiles).resolve()
        s_json,t_json=bs/"scene.json",bt/"tileset.json"
        if s_json.is_file() and t_json.is_file():
            sdata=json.loads(s_json.read_text()); tdata=json.loads(t_json.read_text())
            bfi=sdata.get("frame_index",[])
            same_mode=(
                sdata.get("appearance_mode","vertex")==mode
                and normalize_tag_mask_mode(sdata.get("tag_mask_mode"), mask_tags=sdata.get("mask_tags", True))==eff_mask_mode
                and (mode!="uv" or (sdata.get("atlas_size")==int(atlas_size) and sdata.get("block_size", 256)==int(block_size)))
            )
            if same_mode and bfi and frame_index[:len(bfi)]==bfi and sdata.get("depth_tolerance_m")==tolerance:
                new_frames=frames[len(bfi):]
                stiles={t["id"]:t for t in sdata.get("tiles",[])}
                for bt_rec in tdata.get("tiles",[]):
                    if bt_rec.get("state")=="mesh" and bt_rec["id"] in stiles:
                        bkey=(tuple(np.rint(np.asarray(bt_rec["bounds_m"],float).ravel()*10000).astype(int)),bt_rec["sha256"])
                        reusable[bkey]=(bs,stiles[bt_rec["id"]])
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=output.parent/("."+output.name+"-"+uuid4().hex);stage.mkdir()
    records=[];seen=set()
    frame_cache=BoundedFrameCache(
        max_items=sched["cache_max_items"] if sched else 24,
        max_bytes=sched["cache_max_bytes"] if sched else 256*1024*1024,
    )
    mesh_tiles = [t for t in data["tiles"] if t["state"] == "mesh"]
    mesh_aabbs = [(np.asarray(t["bounds_m"][0], float), np.asarray(t["bounds_m"][1], float)) for t in mesh_tiles]
    tile_frames_idx = index_frames_to_aabbs(frames, mesh_aabbs, tolerance, visible)
    new_frames_idx = index_frames_to_aabbs(new_frames, mesh_aabbs, tolerance, visible) if new_frames is not frames else tile_frames_idx
    try:
        mesh_idx = 0
        aabb_idx = 0
        for t in data["tiles"]:
            if cancel_event is not None:
                is_set = cancel_event() if callable(cancel_event) else bool(cancel_event.is_set())
                if is_set:
                    raise BakingCancelledError(f"Scene texturing cancelled before tile {t['id']}")
            ident = t["id"]
            if not TILE_ID.fullmatch(ident) or ident in seen:
                raise ValueError("Invalid tile ID")
            seen.add(ident)
            if t["state"] == "empty":
                continue
            if t["state"] != "mesh":
                raise ValueError("Invalid tile state")
            p = source / ident / "mesh.ply"
            if t["uri"] != ident + "/mesh.ply" or sha(p) != t["sha256"]:
                raise ValueError("Tile checksum mismatch")
            bkey = (tuple(np.rint(np.asarray(t["bounds_m"], float).ravel() * 10000).astype(int)), t["sha256"])
            touched_rgb = bool(new_frames_idx[aabb_idx])
            tile_frames = [frames[fi] for fi in tile_frames_idx[aabb_idx]]
            aabb_idx += 1
            if bkey in reusable and not touched_rgb:
                bs, rec = reusable[bkey]
                lv = rec["levels"][0]
                src_glb = bs / lv["uri"]
                src_obs = bs / rec["observation_uri"]
                if src_glb.is_file() and src_obs.is_file() and sha(src_glb) == lv["sha256"] and sha(src_obs) == rec["observation_sha256"]:
                    dest = stage / (ident + "-lod0.glb")
                    provenance = stage / (ident + "-observations.npy")
                    shutil.copyfile(src_glb, dest)
                    shutil.copyfile(src_obs, provenance)
                    records.append({**rec, "id": ident, "observation_uri": provenance.name,
                                    "levels": [{**lv, "uri": dest.name}]})
                    continue
            v, f = read_mesh(p)
            if len(v) != t["vertices"] or len(f) != t["triangles"]:
                raise ValueError("Tile count mismatch")
            dest = stage / (ident + "-lod0.glb")
            extra_rec = {}
            if mode == "uv":
                ov, of, ouvs = build_uv_atlas(v, f, atlas_size=int(atlas_size))
                blk_ckpt = (Path(checkpoint_dir) / ident) if checkpoint_dir is not None else None
                png, stats = bake_atlas(
                    ov, of, ouvs, tile_frames, tolerance=tolerance, atlas_size=int(atlas_size),
                    mask_tags=mask_tags, harmonize=harmonize,
                    tag_mask_mode=eff_mask_mode, block_size=int(block_size),
                    white_balance=white_balance, multi_band=multi_band,
                    checkpoint_dir=blk_ckpt, cancel_event=cancel_event,
                    validated_bounded_baking=validated_bounded_baking, allow_8192=allow_8192,
                    load_fn=lambda folder, m, w, h, snaps: _load_frame_data(folder, m, w, h, snaps, frame_cache),
                    visible_fn=visible,
                )
                write_glb(dest, ov, of, t["bounds_m"][0], uvs=ouvs, texture_png=png)
                selected = stats["selected"]
                out_v, out_f = ov, of
                extra_rec = {
                    "colored_texels": stats["observed_texels"],
                    "unobserved_texels": stats["unobserved_texels"],
                    "clean_texels": stats["clean_texels"],
                    "fallback_masked_texels": stats["fallback_masked_texels"],
                    "strict_excluded_texels": stats["strict_excluded_texels"],
                    "missing_coverage_texels": stats["missing_coverage_texels"],
                    "missing_coverage_fraction": stats["missing_coverage_fraction"],
                    "texels_per_m2": stats["texels_per_m2"],
                    "tag_mask_mode": eff_mask_mode,
                    "block_size": stats["block_size"],
                }
                if stats.get("missing_coverage_mask_png"):
                    miss_file = stage / (ident + "-missing-coverage.png")
                    miss_file.write_bytes(stats["missing_coverage_mask_png"])
                    extra_rec["missing_coverage_uri"] = miss_file.name
                if compress_ktx2:
                    arch_png = stage / (ident + "-archival.png")
                    ktx2_path = stage / (ident + "-visual.ktx2")
                    extra_rec["ktx2_status"] = export_ktx2_texture(png, ktx2_path, preserve_archival_png_path=arch_png)
                    extra_rec["archival_png_uri"] = arch_png.name
            else:
                colors, selected = paint(v, f, tile_frames, tolerance, cache=frame_cache)
                write_glb(dest, v, f, t["bounds_m"][0], colors)
                out_v, out_f = v, f
            # -1 means no accepted image; this sidecar is independent of RGB.
            provenance=stage/(ident+"-observations.npy");np.save(provenance,selected,allow_pickle=False)
            records.append({"id":ident,"bounds_m":[out_v.min(0).tolist(),out_v.max(0).tolist()],
                            "colored_vertices":int(np.count_nonzero(selected>=0)),
                            "unobserved_vertices":int(np.count_nonzero(selected<0)),
                            **extra_rec,
                            "observation_uri":provenance.name,"observation_sha256":sha(provenance),
                            "levels":[{"level":0,"uri":dest.name,"bytes":dest.stat().st_size,"sha256":sha(dest),
                                       "vertices":len(out_v),"triangles":len(out_f)}]})
            mesh_idx+=1
            if progress is not None:
                label="Texturing UV GLB" if mode=="uv" else "Coloring GLB"
                progress(mesh_idx,len(mesh_tiles),f"{label} tile {mesh_idx}/{len(mesh_tiles)}")
        if not records: raise ValueError("No mesh tiles")
        if any(sha(folder/"rgb.jpg")!=expected for (folder,*_),expected in zip(frames,rgb_hashes)):
            raise ValueError("Source RGB changed during processing")
        desc=("depth-checked exposure-harmonized UV atlas PNG" if mode=="uv"
              else "depth-checked linear vertex colors, no UV atlas")
        result={"schema_version":1,"format":"scanmerge-streaming-catalogue","reference":data["reference"],
                "coordinates":"metric reference session, Y up","scene":{"building":building,"floor":floor,"room":room},
                "source_tileset_sha256":sha(source/"tileset.json"),"voxel_m":data["voxel_m"],
                "appearance":desc,"appearance_mode":mode,"atlas_size":int(atlas_size) if mode=="uv" else None,
                "tag_mask_mode":eff_mask_mode,"block_size":int(block_size) if mode=="uv" else None,
                "white_balance":bool(white_balance),"multi_band":bool(multi_band),
                "cache_stats":frame_cache.stats(),
                "depth_tolerance_m":tolerance,"frame_index":frame_index,
                "tiles":records}
        atomic_json(stage/"scene.json",result);stage.rename(output)
    finally:shutil.rmtree(stage,ignore_errors=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("output",type=Path);p.add_argument("captures",nargs="+",type=Path)
    p.add_argument("--depth-tolerance-mm",type=float,default=30)
    p.add_argument("--mode",choices=["vertex","uv"],default="vertex")
    p.add_argument("--atlas-size",type=int,default=1024)
    p.add_argument("--no-mask-tags",action="store_true");p.add_argument("--no-harmonize",action="store_true")
    p.add_argument("--building",default="");p.add_argument("--floor",default="");p.add_argument("--room",default="")
    a=p.parse_args();r=export(a.source,a.captures,a.output,a.depth_tolerance_mm/1000,a.building,a.floor,a.room,
                              mode=a.mode,atlas_size=a.atlas_size,mask_tags=not a.no_mask_tags,harmonize=not a.no_harmonize)
    print(json.dumps({"tiles":len(r["tiles"]),"mode":a.mode,"colored_vertices":sum(t["colored_vertices"] for t in r["tiles"]),
                      "unobserved_vertices":sum(t["unobserved_vertices"] for t in r["tiles"])}))

if __name__=="__main__":main()
