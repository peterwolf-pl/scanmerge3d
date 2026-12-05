"""Bounded-region metric TSDF integration from native ARKit capture frames.

A region is a dense working volume with explicit memory cap. Reconstruct rooms
or machine-sized tiles independently. This is not a full out-of-core TSDF.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from skimage.measure import marching_cubes
from .capture import projection
from .layout import frame_directories
from .pointcloud import _raster

class NoSurface(ValueError):
    pass

class Volume:
    def __init__(self, lower, upper, voxel=.02, truncation=None, max_voxels=8_000_000):
        self.lower=np.asarray(lower,dtype=float)
        upper=np.asarray(upper,dtype=float)
        self.voxel=float(voxel)
        self.trunc=float(4*voxel if truncation is None else truncation)
        if self.lower.shape!=(3,) or upper.shape!=(3,) or not np.isfinite(np.r_[self.lower,upper,self.voxel,self.trunc]).all():
            raise ValueError("Invalid bounds or resolution")
        if not .003<=self.voxel<=.2 or not self.voxel<=self.trunc<=10*self.voxel or np.any(upper<=self.lower):
            raise ValueError("Invalid bounds, voxel size or truncation")
        import math
        shape=tuple(math.ceil(float(v))+1 for v in (upper-self.lower)/self.voxel)
        if min(shape)<2 or math.prod(shape)>max_voxels:
            raise ValueError("Volume exceeds voxel budget; split ROI or increase voxel size")
        self.shape=shape
        self.values=np.zeros(shape,dtype=np.float32)
        self.weights=np.zeros(shape,dtype=np.float32)
        self.frames=0
        self.grid_origin=self.lower.copy()
        self.grid_start=np.zeros(3,dtype=int)

    @classmethod
    def from_grid(cls,origin,start,stop,voxel,max_voxels=8_000_000):
        import math
        origin=np.asarray(origin,float);start=np.asarray(start,int);stop=np.asarray(stop,int)
        shape=tuple(int(n) for n in stop-start+1)
        if origin.shape!=(3,) or start.shape!=(3,) or stop.shape!=(3,) or not np.isfinite(origin).all() or not .003<=voxel<=.2 or min(shape)<2 or math.prod(shape)>max_voxels:
            raise ValueError('Invalid lattice or voxel budget')
        obj=cls.__new__(cls)
        obj.grid_origin=origin;obj.grid_start=start;obj.lower=origin+start*voxel
        obj.voxel=float(voxel);obj.trunc=4*voxel;obj.shape=shape
        obj.values=np.zeros(shape,dtype=np.float32);obj.weights=np.zeros(shape,dtype=np.float32);obj.frames=0
        return obj

    def integrate(self, depth, confidence, K, T, rgb_size, min_confidence=2, chunk=131072):
        depth=np.asarray(depth,dtype=float)
        confidence=np.asarray(confidence)
        K,T=np.asarray(K,float),np.asarray(T,float)
        P=projection(K,T)
        if depth.ndim!=2 or confidence.shape!=depth.shape or min_confidence not in (0,1,2) or chunk<1:
            raise ValueError("Invalid depth raster or sampling settings")
        w_rgb,h_rgb=rgb_size
        h,w=depth.shape
        if min(w,h,w_rgb,h_rgb)<=0:
            raise ValueError("Invalid dimensions")
        nx,ny,nz=self.shape
        # Quick conservative frustum check on the 8 volume corners.
        lo=self.lower
        hi=self.grid_origin+(self.grid_start+np.asarray(self.shape)-1)*self.voxel
        c0=np.array([[lo[0],lo[1],lo[2]],[hi[0],lo[1],lo[2]],[lo[0],hi[1],lo[2]],[hi[0],hi[1],lo[2]],
                     [lo[0],lo[1],hi[2]],[hi[0],lo[1],hi[2]],[lo[0],hi[1],hi[2]],[hi[0],hi[1],hi[2]]])
        qc=c0@P[:,:3].T+P[:,3]
        cx,cy,cz=qc.T
        if np.max(cz)<=.15 or np.min(cz)>5+self.trunc:
            self.frames+=1
            return
        if (np.max(cx+.5*cz)<-1e-7 or np.max((w_rgb-.5)*cz-cx)<-1e-7
                or np.max(cy+.5*cz)<-1e-7 or np.max((h_rgb-.5)*cz-cy)<-1e-7):
            self.frames+=1
            return
        xs=(np.arange(nx)+self.grid_start[0])*self.voxel+self.grid_origin[0]
        ys=(np.arange(ny)+self.grid_start[1])*self.voxel+self.grid_origin[1]
        zs=(np.arange(nz)+self.grid_start[2])*self.voxel+self.grid_origin[2]
        # Precompute separable axis projections: O(nx+ny+nz) instead of unravel_index.
        px=xs[:,None]*P[:,0]; py=ys[:,None]*P[:,1]; pz=zs[:,None]*P[:,2]+P[:,3]
        pyz_x=(py[:,None,0]+pz[None,:,0])
        pyz_y=(py[:,None,1]+pz[None,:,1])
        pyz_z=(py[:,None,2]+pz[None,:,2])
        pad_d=np.pad(depth,1,mode="edge")
        jump=np.maximum.reduce([
            np.abs(pad_d[1:-1,1:-1]-pad_d[:-2,1:-1]),
            np.abs(pad_d[1:-1,1:-1]-pad_d[2:,1:-1]),
            np.abs(pad_d[1:-1,1:-1]-pad_d[1:-1,:-2]),
            np.abs(pad_d[1:-1,1:-1]-pad_d[1:-1,2:]),
        ])
        valid_px=np.isfinite(depth)&(depth>=.15)&(depth<=5)&(confidence>=min_confidence)&(confidence<=2)&(jump<=np.maximum(.06,.04*depth))
        sx=w/w_rgb; sy=h/h_rgb
        z_max=5.+self.trunc
        slab=max(1,chunk//max(1,ny*nz))
        for x0 in range(0,nx,slab):
            x1=min(x0+slab,nx)
            qz=px[x0:x1,None,None,2]+pyz_z[None,:,:]
            front=np.isfinite(qz)&(qz>.15)&(qz<=z_max)
            if not np.any(front):
                continue
            ii,jj,kk=np.nonzero(front)
            z=qz[ii,jj,kk]
            xi=x0+ii
            qx=px[xi,0]+pyz_x[jj,kk]
            qy=px[xi,1]+pyz_y[jj,kk]
            u=(qx/z+.5)*sx-.5
            v=(qy/z+.5)*sy-.5
            inside=(u>=-.5)&(u<w-.5)&(v>=-.5)&(v<h-.5)
            if not np.any(inside):
                continue
            xi,jj,kk,z=xi[inside],jj[inside],kk[inside],z[inside]
            ui=np.floor(u[inside]+.5).astype(int)
            vi=np.floor(v[inside]+.5).astype(int)
            d=depth[vi,ui]; c=confidence[vi,ui]
            sdf=d-z
            good=valid_px[vi,ui]&(sdf>=-self.trunc)
            if not np.any(good):
                continue
            xi,jj,kk,sdf,c,d_good=xi[good],jj[good],kk[good],sdf[good],c[good],d[good]
            obs=np.clip(sdf/self.trunc,-1,1)
            # Confidence + range weighting; close high-confidence scans dominate far LiDAR passes.
            range_w=np.clip(1.5/np.maximum(d_good,1.),.35,1.)
            add=(np.choose(c.astype(int),[.25,.5,1.])*range_w).astype(np.float32)
            old=self.weights[xi,jj,kk]
            self.values[xi,jj,kk]=(self.values[xi,jj,kk]*old+obs*add)/(old+add)
            self.weights[xi,jj,kk]=old+add
        self.frames+=1

    def mesh(self, min_weight=2., grid_coordinates=False):
        if not np.isfinite(min_weight) or min_weight<=0:
            raise ValueError("Invalid minimum weight")
        known=self.weights>=min_weight
        if not np.any(known) or not np.any(self.values[known]<0) or not np.any(self.values[known]>0):
            raise NoSurface("No observed zero crossing")
        field=self.values.copy()
        field[~known]=1.
        try:
            verts,faces,_,_=marching_cubes(field,level=0,allow_degenerate=False,mask=known)
        except RuntimeError as exc:
            if 'No surface found' in str(exc): raise NoSurface(str(exc)) from exc
            raise
        # Discard triangles from cells touching any unknown corner. This is
        # deliberately conservative near holes; no closure of unseen surfaces.
        cell=np.floor(verts[faces].mean(axis=1)+1e-6).astype(int)
        cell=np.clip(cell,0,np.asarray(self.shape)-2)
        valid=np.ones(len(faces),dtype=bool)
        for dx in (0,1):
            for dy in (0,1):
                for dz in (0,1):
                    valid &= known[cell[:,0]+dx,cell[:,1]+dy,cell[:,2]+dz]
        faces=faces[valid]
        if not len(faces): raise NoSurface("No fully observed surface cells")
        used,inv=np.unique(faces.ravel(),return_inverse=True)
        vertices=verts[used].astype(float)
        return (vertices if grid_coordinates else (vertices+self.grid_start)*self.voxel+self.grid_origin),inv.reshape(-1,3)

def integrate_capture(volume, root, alignment=None, min_confidence=2, frame_step=1):
    root=Path(root)
    manifest=json.loads((root/"manifest.json").read_text())
    A=np.eye(4) if alignment is None else np.asarray(alignment,float)
    projection(np.eye(3),A)
    if frame_step<1: raise ValueError("Invalid frame step")
    used=0
    for folder in frame_directories(root,manifest)[::frame_step]:
        meta=json.loads((folder/"frame.json").read_text())
        if not meta.get("depth") or not meta.get("confidence"): continue
        d=_raster(folder,meta["depth"],"<f4","depth.f32le")
        c=_raster(folder,meta["confidence"],"u1","confidence.u8")
        volume.integrate(d,c,meta["intrinsics"],A@np.asarray(meta["T_arkit_camera"],float),
                         (meta["rgb_width"],meta["rgb_height"]),min_confidence)
        used+=1
    return used

def write_mesh(path, vertices, faces):
    path=Path(path)
    face_dtype=np.dtype([("n","u1"),("indices","<i4",(3,))])
    data=np.empty(len(faces),dtype=face_dtype)
    data["n"]=3;data["indices"]=faces
    header=("ply\nformat binary_little_endian 1.0\n"
            "comment ScanMerge3D metric observed TSDF surface\n"
            f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    with path.open("xb") as f:
        try:
            f.write(header.encode("ascii"))
            f.write(np.asarray(vertices,dtype="<f4").tobytes())
            f.write(data.tobytes())
        except BaseException:
            f.close();path.unlink(missing_ok=True);raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures",nargs="+",type=Path)
    parser.add_argument("--network",type=Path,help="Successful network.json, keyed by capture directory name")
    parser.add_argument("--bounds",nargs=6,type=float,required=True,metavar=("XMIN","YMIN","ZMIN","XMAX","YMAX","ZMAX"))
    parser.add_argument("--voxel-mm",type=float,default=20)
    parser.add_argument("--min-confidence",type=int,choices=[0,1,2],default=2)
    parser.add_argument("--min-weight",type=float,default=2.)
    parser.add_argument("--frame-step",type=int,default=1)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if len(args.captures)>1 and args.network is None:
        parser.error("Multiple sessions require a successful network transform")
    if len({p.name for p in args.captures})!=len(args.captures):
        parser.error("Capture directory names must be distinct")
    transforms={}
    if args.network:
        network=json.loads(args.network.read_text())
        if not network.get("ready_for_export"): parser.error("Network is not approved for export")
        transforms=network["T_reference_session"]
        if any(p.name not in transforms for p in args.captures): parser.error("Capture missing from network")
    vol=Volume(args.bounds[:3],args.bounds[3:],args.voxel_mm/1000)
    reports={p.name:integrate_capture(vol,p,transforms.get(p.name),args.min_confidence,args.frame_step) for p in args.captures}
    vertices,faces=vol.mesh(args.min_weight)
    write_mesh(args.output,vertices,faces)
    print(json.dumps({"frames":reports,"grid":vol.shape,"vertices":len(vertices),"triangles":len(faces),
                      "voxel_mm":args.voxel_mm,"observed_fraction":float(np.mean(vol.weights>=args.min_weight))}))

if __name__=="__main__":
    main()
