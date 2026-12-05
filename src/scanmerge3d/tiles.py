"""Sequential, resumable TSDF tiles on one metric lattice."""
from collections import OrderedDict
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import itertools
import json
import math
import os
import shutil
from pathlib import Path
from uuid import uuid4
import numpy as np
import cv2
from .calibration import load_calibration, has_distortion, has_rgb_depth_offset, depth_intrinsics, undistort_image
from .capture import projection
from .fusion import Volume, NoSurface, write_mesh
from .fusion_metal import MetalTSDFClient, find_metal_worker, metal_capability
from .layout import FRAME, frame_directories
from .pointcloud import _raster


def plan_tiles(bounds, voxel, cells=96, halo=4):
    b=np.asarray(bounds,float)
    if b.shape!=(6,) or not np.isfinite(b).all() or np.any(b[3:]<=b[:3]):
        raise ValueError('Invalid ROI bounds')
    if not .003<=voxel<=.2 or not 8<=cells<=180 or not 4<=halo<=16:
        raise ValueError('Invalid voxel, tile or halo setting')
    ratio=(b[3:]-b[:3])/voxel
    nearest=np.rint(ratio)
    ratio=np.where(np.abs(ratio-nearest)<=1e-9,nearest,ratio)
    shape=tuple(max(1,math.ceil(float(x))) for x in ratio)
    counts=tuple(math.ceil(n/cells) for n in shape)
    if math.prod(counts)>10000 or (cells+2*halo+1)**3>8_000_000:
        raise ValueError('Tile count or per-tile voxel budget exceeded')
    tiles=[]
    for i in itertools.product(*(range(n) for n in counts)):
        lo=np.array(i)*cells; hi=np.minimum(lo+cells,shape)
        tiles.append({'id':'tile-'+'-'.join(map(str,i)), 'lo':lo.tolist(),'hi':hi.tolist(),
                      'halo_lo':np.maximum(0,lo-halo).tolist(),
                      'halo_hi':np.minimum(shape,hi+halo).tolist()})
    return b[:3],np.array(shape),tiles


def select_faces(vertices,faces,lo,hi,shape):
    """Half-open core ownership in global lattice coordinates; last edge closed."""
    lo,hi,shape=map(np.asarray,(lo,hi,shape))
    center=vertices[faces].mean(axis=1)
    snap=np.rint(center)
    center=np.where(np.abs(center-snap)<1e-5,snap,center)
    keep=np.all((center>=lo)&((center<hi)|((hi==shape)&(center<=hi))),axis=1)
    faces=faces[keep]
    used,indices=np.unique(faces.ravel(),return_inverse=True)
    return vertices[used],indices.reshape(-1,3)


def visible(P, width, height, lower, upper, trunc):
    """Conservative AABB/frustum test; false positives are safe."""
    pts=np.array(list(itertools.product(*zip(lower,upper))))
    q=pts@P[:,:3].T+P[:,3]; x,y,z=q.T
    planes=(z-.15,5+trunc-z,x+.5*z,(width-.5)*z-x,
            y+.5*z,(height-.5)*z-y)
    return not any(np.max(p)<-1e-7 for p in planes)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    temp=path.with_name('.'+path.name+'-'+uuid4().hex)
    try:
        temp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
        os.replace(temp,path)
    finally: temp.unlink(missing_ok=True)


def _submap_matrix(entries, segment, frame_index):
    if not entries:
        return None
    for entry in entries:
        seg = entry.get('segment', '')
        if (not seg or seg == segment) and int(entry['index_lo']) <= frame_index <= int(entry['index_hi']):
            M = np.asarray(entry['M'], float)
            projection(np.eye(3), M)
            return None if np.allclose(M, np.eye(4), atol=1e-9) else M
    return None

def index_frames(captures,network,frame_step):
    if frame_step<1 or not captures or len({p.name for p in captures})!=len(captures):
        raise ValueError('Invalid or duplicate captures')
    if len(captures)>1 and network is None:
        raise ValueError('Multiple captures require a successful network')
    transforms={} if network is None else network['T_reference_session']
    if network is not None and (not network.get('ready_for_export') or any(p.name not in transforms for p in captures)):
        raise ValueError('Network is not approved or missing a session')
    submap_map={} if network is None else network.get('submap_corrections',{})
    frames=[]; sources=[]
    for root in captures:
        manifest_path=root/'manifest.json'; manifest=json.loads(manifest_path.read_text())
        if manifest.get('state')!='complete': raise ValueError('Only complete captures can be tiled')
        A=np.asarray(transforms.get(root.name,np.eye(4)),float)
        projection(np.eye(3),A)
        cal=load_calibration(root)
        use_dist=has_distortion(cal)
        T_rd=np.asarray(cal['T_rgb_depth'],float) if has_rgb_depth_offset(cal) else None
        raw_submaps=submap_map.get(root.name) or []
        non_id_submaps=[e for e in raw_submaps if not np.allclose(np.asarray(e['M'],float),np.eye(4),atol=1e-9)]
        h=hashlib.sha256(); h.update(sha(manifest_path).encode())
        if cal is not None:
            h.update(json.dumps(cal,sort_keys=True).encode())
        for folder in frame_directories(root,manifest)[::frame_step]:
            meta_path=folder/'frame.json'; m=json.loads(meta_path.read_text())
            h.update(folder.relative_to(root).as_posix().encode());h.update(sha(meta_path).encode())
            if not m.get('depth') or not m.get('confidence'): continue
            seg=folder.parent.name if manifest.get('schema_version')==2 else ''
            f_idx=int(m['index']) if 'index' in m else int(FRAME.fullmatch(folder.name)[1])
            M_sm=_submap_matrix(raw_submaps,seg,f_idx)
            T_base=A@np.asarray(m['T_arkit_camera'],float)
            T=T_base if M_sm is None else M_sm@T_base
            K=np.asarray(m['intrinsics'],float)
            P=projection(K,T); w,hh=int(m['rgb_width']),int(m['rgb_height'])
            if min(w,hh)<=0: raise ValueError('Invalid image dimensions')
            if use_dist:
                m['_distortion']=cal['distortion']
            if T_rd is not None:
                m['_T_depth']=T@T_rd
                m['_P_depth']=projection(K,m['_T_depth'])
            snapshots=[]
            for name in ('depth.f32le','confidence.u8'):
                p=folder/name; before=p.stat(); h.update(sha(p).encode());after=p.stat()
                if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                    raise ValueError('Source changed during indexing')
                snapshots.append((after.st_size,after.st_mtime_ns))
            frames.append((folder,m,K,T,P,w,hh,snapshots))
            if len(frames)>100000: raise ValueError('Frame index exceeds prototype budget')
        rec={'name':root.name,'session_id':manifest['session_id'],'sha256':h.hexdigest(),'transform':A.tolist()}
        if non_id_submaps:
            rec['submap_corrections']=non_id_submaps
        sources.append(rec)
    if not frames: raise ValueError('No eligible depth frames')
    return frames,sources


_DISTORT_MAPS={}

def _load_rasters(folder, m, snapshots, cache=None, max_cached=128):
    for name, expected in zip(('depth.f32le', 'confidence.u8'), snapshots):
        st = (folder / name).stat()
        if (st.st_size, st.st_mtime_ns) != expected:
            raise ValueError('Capture changed during processing')
    if cache is not None and folder in cache:
        cache.move_to_end(folder)
        return cache[folder]
    d = _raster(folder, m['depth'], '<f4', 'depth.f32le')
    c = _raster(folder, m['confidence'], 'u1', 'confidence.u8')
    dist = m.get('_distortion')
    if dist is not None:
        Kd = depth_intrinsics(m['intrinsics'], (int(m['rgb_width']), int(m['rgb_height'])), (d.shape[1], d.shape[0]))
        d = undistort_image(d, Kd, dist, _DISTORT_MAPS, cv2.INTER_NEAREST)
        c = undistort_image(c, Kd, dist, _DISTORT_MAPS, cv2.INTER_NEAREST)
    if cache is not None:
        cache[folder] = (d, c)
        if len(cache) > max_cached:
            cache.popitem(last=False)
    return d, c


def _open_metal_backend(backend):
    if backend not in ('auto', 'metal', 'cpu'):
        raise ValueError("Invalid TSDF backend; expected 'auto', 'metal', or 'cpu'")
    if backend == 'cpu':
        return None
    if backend == 'metal':
        if find_metal_worker() is None:
            raise RuntimeError('Metal TSDF binary not found; run apps/macos-tsdf/build.sh')
        return MetalTSDFClient()
    return MetalTSDFClient() if metal_capability().get('available') else None


def reconstruct_tile(origin,shape,tile,voxel,frames,confidence,min_weight,cache=None,metal_client=None,frame_ids=None):
    low=np.asarray(tile['halo_lo']); high=np.asarray(tile['halo_hi'])
    vol=Volume.from_grid(origin,low,high,voxel)
    used=0
    if metal_client is not None:
        views=[]
        if frame_ids is None:
            frame_ids={}
        for folder,m,K,T,P,w,h,snapshots in frames:
            P_d=m.get('_P_depth',P)
            if not visible(P_d,w,h,origin+low*voxel,origin+high*voxel,vol.trunc): continue
            d,c=_load_rasters(folder,m,snapshots,cache)
            fid=frame_ids.get(folder)
            if fid is None:
                fid=len(frame_ids)+1
                frame_ids[folder]=fid
            metal_client.register_frame(fid,d,c)
            views.append((fid,K,m.get('_T_depth',T),w,h,d.shape[1],d.shape[0]))
            used+=1
        if views:
            metal_client.integrate_into_volume(vol,views,min_confidence=confidence)
    else:
        for folder,m,K,T,P,w,h,snapshots in frames:
            P_d=m.get('_P_depth',P)
            if not visible(P_d,w,h,origin+low*voxel,origin+high*voxel,vol.trunc): continue
            d,c=_load_rasters(folder,m,snapshots,cache)
            vol.integrate(d,c,K,m.get('_T_depth',T),(w,h),confidence);used+=1
    try: v,f=vol.mesh(min_weight,grid_coordinates=True)
    except NoSurface: return np.empty((0,3)),np.empty((0,3),int),used
    v,f=select_faces(v+low,f,tile['lo'],tile['hi'],shape)
    return origin+v*voxel,f,used


def run(captures,output,bounds,voxel=.02,cells=96,halo=4,network=None,confidence=2,min_weight=2.,frame_step=1,progress=None,backend='auto'):
    if confidence not in (0,1,2) or not math.isfinite(min_weight) or min_weight<=0:
        raise ValueError('Invalid confidence or weight')
    captures=[Path(p).resolve() for p in captures];output=Path(output).resolve()
    if any(output==p or p in output.parents for p in captures): raise ValueError('Output must be outside source captures')
    origin,shape,tiles=plan_tiles(bounds,voxel,cells,halo)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frames,sources=index_frames(captures,network,frame_step)
        config={'schema_version':1,'origin_m':origin.tolist(),'cell_shape':shape.tolist(),
                'voxel_m':voxel,'tile_cells':cells,'halo_cells':halo,'confidence':confidence,
                'min_weight':min_weight,'frame_step':frame_step,'sources':sources,
                'reference':network['reference'] if network else captures[0].name}
        p=output/'config.json'
        if p.exists():
            if json.loads(p.read_text())!=config: raise ValueError('Inputs/settings changed; use a new output directory')
        else: atomic_json(p,config)
        records=[]
        raster_cache=OrderedDict()
        frame_ids={}
        with ExitStack() as stack:
            client_ctx=_open_metal_backend(backend)
            metal_client=stack.enter_context(client_ctx) if client_ctx is not None else None
            used_backend='metal' if metal_client is not None else 'cpu'
            for idx,tile in enumerate(tiles,1):
                folder=output/tile['id']; meta=folder/'tile.json'
                if folder.exists():
                    r=json.loads(meta.read_text())
                    if any(r[k]!=v for k,v in tile.items()): raise ValueError('Existing tile metadata mismatch')
                    if r['state']=='mesh':
                        if sha(folder/'mesh.ply')!=r['sha256']: raise ValueError('Existing tile checksum mismatch')
                    elif r['state']!='empty': raise ValueError('Invalid tile state')
                else:
                    stage=output/('.'+tile['id']+'-'+uuid4().hex);stage.mkdir()
                    try:
                        v,f,used=reconstruct_tile(origin,shape,tile,voxel,frames,confidence,min_weight,raster_cache,metal_client,frame_ids)
                        r={**tile,'state':'mesh' if len(f) else 'empty','frames_integrated':used,
                           'vertices':len(v),'triangles':len(f), 'bounds_m':(origin+np.array([tile['lo'],tile['hi']])*voxel).tolist()}
                        if len(f):
                            write_mesh(stage/'mesh.ply',v,f);r['sha256']=sha(stage/'mesh.ply');r['uri']=tile['id']+'/mesh.ply'
                        atomic_json(stage/'tile.json',r);stage.rename(folder)
                    finally: shutil.rmtree(stage,ignore_errors=True)
                records.append(r)
                if progress is not None:
                    progress(idx, len(tiles), f"TSDF tile {idx}/{len(tiles)} [{used_backend}] ({r['state']})")
                print(tile['id'],r['state'],r['triangles'],flush=True)
        result={**config,'state':'complete','backend':used_backend,'tiles':records,'triangles':sum(r['triangles'] for r in records)}
        atomic_json(output/'tileset.json',result)
        return result


def extend_tiles(base_tiles, captures, output, bounds=None, network=None, progress=None, backend='auto'):
    """Incrementally integrate new capture(s) onto an existing verified TSDF tileset.

    Untouched tiles whose halo AABB is not intersected by any new frame are reused
    directly after SHA-256 verification without recomputing TSDF or Marching Cubes.
    """
    base_dir = Path(base_tiles).resolve()
    output = Path(output).resolve()
    captures = [Path(p).resolve() for p in captures]
    if output == base_dir or base_dir in output.parents or output.exists():
        raise ValueError('Use a new output directory outside base tiles')
    if any(output == p or p in output.parents for p in captures):
        raise ValueError('Output must be outside source captures')
    base_manifest = base_dir / 'tileset.json'
    base = json.loads(base_manifest.read_text())
    if base.get('schema_version') != 1 or base.get('state') != 'complete':
        raise ValueError('Expected complete base TSDF tileset')
    voxel = float(base['voxel_m'])
    cells = int(base['tile_cells'])
    halo = int(base['halo_cells'])
    confidence = int(base['confidence'])
    min_weight = float(base['min_weight'])
    frame_step = int(base['frame_step'])
    base_origin = np.asarray(base['origin_m'], float)
    base_shape = np.asarray(base['cell_shape'], int)
    base_sources = {s['name']: s for s in base['sources']}
    cap_by_name = {c.name: c for c in captures}
    if not set(base_sources).issubset(cap_by_name):
        raise ValueError('Base tileset captures must remain included')
    ordered_captures = [cap_by_name[s['name']] for s in base['sources']] + [
        c for c in captures if c.name not in base_sources
    ]
    new_names = {c.name for c in ordered_captures if c.name not in base_sources}
    if bounds is None:
        origin = base_origin.copy()
        shape = base_shape.copy()
    else:
        b = np.asarray(bounds, float)
        if b.shape != (6,) or not np.isfinite(b).all() or np.any(b[3:] <= b[:3]):
            raise ValueError('Invalid ROI bounds')
        tile_m = cells * voxel
        min_tile = np.floor((np.minimum(b[:3], base_origin) - base_origin) / tile_m + 1e-9).astype(int)
        origin = base_origin + min_tile * tile_m
        hi_ref = np.maximum(b[3:], base_origin + base_shape * voxel)
        ratio = (hi_ref - origin) / voxel
        nearest = np.rint(ratio)
        ratio = np.where(np.abs(ratio - nearest) <= 1e-9, nearest, ratio)
        shape = np.array([max(1, math.ceil(float(x))) for x in ratio], dtype=int)
    counts = tuple(math.ceil(int(n) / cells) for n in shape)
    if math.prod(counts) > 10000 or (cells + 2 * halo + 1) ** 3 > 8_000_000:
        raise ValueError('Tile count or per-tile voxel budget exceeded')
    tiles = []
    for i in itertools.product(*(range(n) for n in counts)):
        lo = np.array(i) * cells
        hi = np.minimum(lo + cells, shape)
        tiles.append({
            'id': 'tile-' + '-'.join(map(str, i)),
            'lo': lo.tolist(), 'hi': hi.tolist(),
            'halo_lo': np.maximum(0, lo - halo).tolist(),
            'halo_hi': np.minimum(shape, hi + halo).tolist(),
        })
    frames, sources = index_frames(ordered_captures, network, frame_step)
    for src in sources[:len(base['sources'])]:
        bsrc = base_sources[src['name']]
        if (
            src['sha256'] != bsrc['sha256']
            or not np.allclose(src['transform'], bsrc['transform'], atol=1e-9)
            or src.get('submap_corrections') != bsrc.get('submap_corrections')
        ):
            raise ValueError(f"Base capture or transform changed: {src['name']}")
    new_frames = [fr for fr in frames if any(p.name in new_names for p in fr[0].parents)]
    trunc = 4 * voxel
    # Key base tiles by their metric physical bounds_m rounded to 0.1 mm for exact lattice lookup.
    base_tile_map = {}
    for bt in base['tiles']:
        key = tuple(np.rint(np.asarray(bt['bounds_m'], float).ravel() * 10000).astype(int))
        base_tile_map[key] = bt
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {
            'schema_version': 1, 'origin_m': origin.tolist(), 'cell_shape': shape.tolist(),
            'voxel_m': voxel, 'tile_cells': cells, 'halo_cells': halo, 'confidence': confidence,
            'min_weight': min_weight, 'frame_step': frame_step, 'sources': sources,
            'reference': network['reference'] if network else ordered_captures[0].name,
        }
        atomic_json(output / 'config.json', config)
        records = []
        reused = 0
        recomputed = 0
        raster_cache = OrderedDict()
        frame_ids = {}
        with ExitStack() as stack:
            client_ctx = _open_metal_backend(backend)
            metal_client = stack.enter_context(client_ctx) if client_ctx is not None else None
            used_backend = 'metal' if metal_client is not None else 'cpu'
            for idx, tile in enumerate(tiles, 1):
                folder = output / tile['id']
                halo_lo_m = origin + np.asarray(tile['halo_lo']) * voxel
                halo_hi_m = origin + np.asarray(tile['halo_hi']) * voxel
                bounds_m = (origin + np.array([tile['lo'], tile['hi']]) * voxel).tolist()
                bkey = tuple(np.rint(np.asarray(bounds_m, float).ravel() * 10000).astype(int))
                touched_by_new = any(visible(P, w, h, halo_lo_m, halo_hi_m, trunc) for _, _, _, _, P, w, h, _ in new_frames)
                bt = base_tile_map.get(bkey)
                can_reuse = (
                    not touched_by_new
                    and bt is not None
                    and np.allclose(origin + np.asarray(tile['halo_lo']) * voxel,
                                    base_origin + np.asarray(bt['halo_lo']) * voxel, atol=1e-7)
                    and np.allclose(origin + np.asarray(tile['halo_hi']) * voxel,
                                    base_origin + np.asarray(bt['halo_hi']) * voxel, atol=1e-7)
                )
                stage = output / ('.' + tile['id'] + '-' + uuid4().hex)
                stage.mkdir()
                try:
                    if can_reuse:
                        r = {
                            **tile, 'state': bt['state'], 'frames_integrated': bt['frames_integrated'],
                            'vertices': bt['vertices'], 'triangles': bt['triangles'], 'bounds_m': bounds_m,
                        }
                        if bt['state'] == 'mesh':
                            src_ply = base_dir / bt['id'] / 'mesh.ply'
                            if sha(src_ply) != bt['sha256']:
                                raise ValueError('Base tile checksum mismatch')
                            shutil.copyfile(src_ply, stage / 'mesh.ply')
                            r['sha256'] = bt['sha256']
                            r['uri'] = tile['id'] + '/mesh.ply'
                        atomic_json(stage / 'tile.json', r)
                        stage.rename(folder)
                        reused += 1
                    else:
                        v, f, used = reconstruct_tile(origin, shape, tile, voxel, frames, confidence, min_weight, raster_cache, metal_client, frame_ids)
                        r = {
                            **tile, 'state': 'mesh' if len(f) else 'empty', 'frames_integrated': used,
                            'vertices': len(v), 'triangles': len(f), 'bounds_m': bounds_m,
                        }
                        if len(f):
                            write_mesh(stage / 'mesh.ply', v, f)
                            r['sha256'] = sha(stage / 'mesh.ply')
                            r['uri'] = tile['id'] + '/mesh.ply'
                        atomic_json(stage / 'tile.json', r)
                        stage.rename(folder)
                        recomputed += 1
                finally:
                    shutil.rmtree(stage, ignore_errors=True)
                records.append(r)
                if progress is not None:
                    progress(idx, len(tiles), f"Extending TSDF tile {idx}/{len(tiles)} [{used_backend}] ({'reused' if can_reuse else r['state']})")
        result = {
            **config, 'state': 'complete', 'backend': used_backend, 'tiles': records,
            'triangles': sum(r['triangles'] for r in records),
            'base_tileset_sha256': sha(base_manifest),
            'reused_tiles': reused, 'recomputed_tiles': recomputed,
        }
        atomic_json(output / 'tileset.json', result)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures',nargs='+',type=Path)
    parser.add_argument('--network',type=Path)
    parser.add_argument('--bounds',nargs=6,type=float,required=True)
    parser.add_argument('--voxel-mm',type=float,default=20)
    parser.add_argument('--tile-cells',type=int,default=96)
    parser.add_argument('--frame-step',type=int,default=1)
    parser.add_argument('--backend',choices=['auto','metal','cpu'],default='auto')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    network=json.loads(args.network.read_text()) if args.network else None
    run(args.captures,args.output,args.bounds,args.voxel_mm/1000,args.tile_cells,network=network,frame_step=args.frame_step,backend=args.backend)

if __name__=='__main__': main()
