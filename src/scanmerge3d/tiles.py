"""Sequential, resumable TSDF tiles on one metric lattice."""
import argparse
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
from .capture import projection
from .fusion import Volume, NoSurface, write_mesh
from .layout import frame_directories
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


def index_frames(captures,network,frame_step):
    if frame_step<1 or not captures or len({p.name for p in captures})!=len(captures):
        raise ValueError('Invalid or duplicate captures')
    if len(captures)>1 and network is None:
        raise ValueError('Multiple captures require a successful network')
    transforms={} if network is None else network['T_reference_session']
    if network is not None and (not network.get('ready_for_export') or any(p.name not in transforms for p in captures)):
        raise ValueError('Network is not approved or missing a session')
    frames=[]; sources=[]
    for root in captures:
        manifest_path=root/'manifest.json'; manifest=json.loads(manifest_path.read_text())
        if manifest.get('state')!='complete': raise ValueError('Only complete captures can be tiled')
        A=np.asarray(transforms.get(root.name,np.eye(4)),float)
        projection(np.eye(3),A)
        h=hashlib.sha256(); h.update(sha(manifest_path).encode())
        for folder in frame_directories(root,manifest)[::frame_step]:
            meta_path=folder/'frame.json'; m=json.loads(meta_path.read_text())
            h.update(folder.relative_to(root).as_posix().encode());h.update(sha(meta_path).encode())
            if not m.get('depth') or not m.get('confidence'): continue
            K=np.asarray(m['intrinsics'],float);T=A@np.asarray(m['T_arkit_camera'],float)
            P=projection(K,T); w,hh=int(m['rgb_width']),int(m['rgb_height'])
            if min(w,hh)<=0: raise ValueError('Invalid image dimensions')
            snapshots=[]
            for name in ('depth.f32le','confidence.u8'):
                p=folder/name; before=p.stat(); h.update(sha(p).encode());after=p.stat()
                if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                    raise ValueError('Source changed during indexing')
                snapshots.append((after.st_size,after.st_mtime_ns))
            frames.append((folder,m,K,T,P,w,hh,snapshots))
            if len(frames)>100000: raise ValueError('Frame index exceeds prototype budget')
        sources.append({'name':root.name,'session_id':manifest['session_id'],'sha256':h.hexdigest(),'transform':A.tolist()})
    if not frames: raise ValueError('No eligible depth frames')
    return frames,sources


def reconstruct_tile(origin,shape,tile,voxel,frames,confidence,min_weight):
    low=np.asarray(tile['halo_lo']); high=np.asarray(tile['halo_hi'])
    vol=Volume.from_grid(origin,low,high,voxel)
    used=0
    for folder,m,K,T,P,w,h,snapshots in frames:
        if not visible(P,w,h,origin+low*voxel,origin+high*voxel,vol.trunc): continue
        for name,expected in zip(('depth.f32le','confidence.u8'),snapshots):
            st=(folder/name).stat()
            if (st.st_size,st.st_mtime_ns)!=expected: raise ValueError('Capture changed during processing')
        d=_raster(folder,m['depth'],'<f4','depth.f32le')
        c=_raster(folder,m['confidence'],'u1','confidence.u8')
        vol.integrate(d,c,K,T,(w,h),confidence);used+=1
    try: v,f=vol.mesh(min_weight,grid_coordinates=True)
    except NoSurface: return np.empty((0,3)),np.empty((0,3),int),used
    v,f=select_faces(v+low,f,tile['lo'],tile['hi'],shape)
    return origin+v*voxel,f,used


def run(captures,output,bounds,voxel=.02,cells=96,halo=4,network=None,confidence=2,min_weight=2.,frame_step=1):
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
        for tile in tiles:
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
                    v,f,used=reconstruct_tile(origin,shape,tile,voxel,frames,confidence,min_weight)
                    r={**tile,'state':'mesh' if len(f) else 'empty','frames_integrated':used,
                       'vertices':len(v),'triangles':len(f), 'bounds_m':(origin+np.array([tile['lo'],tile['hi']])*voxel).tolist()}
                    if len(f):
                        write_mesh(stage/'mesh.ply',v,f);r['sha256']=sha(stage/'mesh.ply');r['uri']=tile['id']+'/mesh.ply'
                    atomic_json(stage/'tile.json',r);stage.rename(folder)
                finally: shutil.rmtree(stage,ignore_errors=True)
            records.append(r)
            print(tile['id'],r['state'],r['triangles'],flush=True)
        result={**config,'state':'complete','tiles':records,'triangles':sum(r['triangles'] for r in records)}
        atomic_json(output/'tileset.json',result)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures',nargs='+',type=Path)
    parser.add_argument('--network',type=Path)
    parser.add_argument('--bounds',nargs=6,type=float,required=True)
    parser.add_argument('--voxel-mm',type=float,default=20)
    parser.add_argument('--tile-cells',type=int,default=96)
    parser.add_argument('--frame-step',type=int,default=1)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    network=json.loads(args.network.read_text()) if args.network else None
    run(args.captures,args.output,args.bounds,args.voxel_mm/1000,args.tile_cells,network=network,frame_step=args.frame_step)

if __name__=='__main__': main()
