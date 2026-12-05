"""Conservative ICP proposal for clouds already registered by AprilTags.

Never changes original captures, network poses or PLY files.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .registration import rigid_fit, transform_points
from .pointcloud import VERTEX
from .preview import sample_ply
from .capture import projection

def read_cloud(path, limit=100000):
    data=np.frombuffer(sample_ply(path,limit),dtype=VERTEX)
    return np.column_stack([data[k] for k in ("x","y","z")]).astype(float)

def _luma(colors):
    c = np.asarray(colors, float)
    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError("Expected Nx3 RGB colors")
    if np.max(c) > 1.0:
        c = c / 255.0
    return 0.2126 * c[:, 0] + 0.7152 * c[:, 1] + 0.0722 * c[:, 2]

def _estimate_normals(target,tree,k=12):
    k_use=min(int(k),len(target))
    if k_use<6:
        return np.zeros((len(target),3),float),np.zeros(len(target),dtype=bool),None
    _,nbr=tree.query(target,k=k_use)
    pts=target[nbr]
    centered=pts-pts.mean(axis=1,keepdims=True)
    cov=np.einsum("nki,nkj->nij",centered,centered)
    vals,vecs=np.linalg.eigh(cov)
    normals=vecs[:,:,0]
    surface=vals[:,0]<=0.12*np.maximum(vals[:,2],1e-12)
    return normals,surface,nbr

def _estimate_color_gradients(target,nbr,normals,luma):
    pts=target[nbr]
    dp=pts-target[:,None,:]
    n=normals[:,None,:]
    dp_tan=dp-np.sum(dp*n,axis=2,keepdims=True)*n
    dl=luma[nbr]-luma[:,None]
    H=np.einsum("nki,nkj->nij",dp_tan,dp_tan)
    H+=1e-4*np.eye(3)[None,:,:]+10.0*np.einsum("ni,nj->nij",normals,normals)
    rhs=np.einsum("nki,nk->ni",dp_tan,dl)
    grad=np.linalg.solve(H,rhs[...,None])[...,0]
    gn=np.linalg.norm(grad,axis=1,keepdims=True)
    scale=np.minimum(1.0,15.0/np.maximum(gn,1e-12))
    return grad*scale

def _point_to_plane_step(src,dst,normals,huber_delta=0.01,src_luma=None,tgt_luma=None,tgt_grad=None,color_weight=0.0):
    J_geo=np.column_stack([np.cross(src,normals),normals])
    r_geo=np.sum((dst-src)*normals,axis=1)
    w_geo=np.where(np.abs(r_geo)<=huber_delta,1.0,huber_delta/np.maximum(np.abs(r_geo),1e-12))
    use_c=(src_luma is not None and tgt_luma is not None and tgt_grad is not None and color_weight>0)
    gw=(1.0-color_weight) if use_c else 1.0
    wg=(w_geo*gw)/(huber_delta*huber_delta)
    H=(J_geo*wg[:,None]).T@J_geo+1e-6*np.eye(6)
    g=(J_geo*wg[:,None]).T@r_geo
    if use_c:
        h_c=0.15
        col_bias=float(np.median(src_luma-tgt_luma))
        r_col=(src_luma-col_bias)-tgt_luma-np.sum(tgt_grad*(src-dst),axis=1)
        w_col=np.where(np.abs(r_col)<=h_c,1.0,h_c/np.maximum(np.abs(r_col),1e-12))
        wc=(w_col*color_weight)/(h_c*h_c)
        J_col=np.column_stack([np.cross(src,tgt_grad),tgt_grad])
        H+=(J_col*wc[:,None]).T@J_col
        g+=(J_col*wc[:,None]).T@r_col
    dx=np.linalg.solve(H,g)
    T=np.eye(4)
    T[:3,:3]=Rotation.from_rotvec(dx[:3]).as_matrix()
    T[:3,3]=dx[3:]
    return T

def refine(source,target,max_distance=.04,trim=.8,max_iterations=40,
           max_shift=.03,max_rotation_deg=2.,min_overlap=.3,method="auto",
           src_colors=None,tgt_colors=None,color_weight=.1):
    source,target=np.asarray(source,float),np.asarray(target,float)
    if any(p.ndim!=2 or p.shape[1]!=3 or len(p)<30 or not np.isfinite(p).all()
           for p in (source,target)):
        raise ValueError("Need at least 30 finite points per cloud")
    if not (0<max_distance<=.2 and .5<=trim<=1 and 0<min_overlap<=1
            and 0<max_shift<=.2 and 0<max_rotation_deg<=10 and 1<=max_iterations<=100):
        raise ValueError("Invalid refinement settings")
    if method not in ("auto","point_to_point","point_to_plane"):
        raise ValueError("Invalid ICP method")
    if not 0<=color_weight<1:
        raise ValueError("Invalid color_weight")
    tree=cKDTree(target)
    target_normals,is_surface,nbr=_estimate_normals(target,tree)
    use_plane=(method=="point_to_plane") or (method=="auto" and float(np.mean(is_surface))>=.6)
    use_color=(use_plane and src_colors is not None and tgt_colors is not None and nbr is not None and color_weight>0)
    src_luma=_luma(src_colors) if use_color else None
    tgt_luma=_luma(tgt_colors) if use_color else None
    if use_color and (len(src_luma)!=len(source) or len(tgt_luma)!=len(target)):
        raise ValueError("Color array length mismatch")
    tgt_grad=_estimate_color_gradients(target,nbr,target_normals,tgt_luma) if use_color else None
    huber_delta=max(0.004,max_distance*0.25)
    center=source.mean(axis=0)
    T=np.eye(4)
    def matches(M):
        moved=transform_points(M,source)
        dist,idx=tree.query(moved,k=1)
        good=np.flatnonzero(dist<=max_distance)
        if len(good)<30 or len(good)/len(source)<min_overlap:
            raise ValueError("Insufficient overlap")
        count=max(30,int(len(good)*trim))
        good=good[np.argsort(dist[good],kind="stable")[:count]]
        return moved,good,idx,dist
    def score(M):
        # Fixed population and cutoff: no apparent improvement from losing points.
        moved=transform_points(M,source)
        d,idx=tree.query(moved,k=1)
        d_clip=np.minimum(d,max_distance)
        geo_rmse=float(np.sqrt(np.mean(d_clip**2)))
        overlap=float(np.mean(d<=max_distance))
        if use_plane:
            hub=np.where(d_clip<=huber_delta,0.5*d_clip*d_clip,huber_delta*(d_clip-0.5*huber_delta))
            geo_obj=float(np.sqrt(np.mean(2.0*hub)))
        else:
            geo_obj=geo_rmse
        if not use_color:
            return geo_rmse,geo_obj,overlap
        in_d=d<=max_distance
        if np.any(in_d):
            col_diff=src_luma[in_d]-tgt_luma[idx[in_d]]
            c_err=np.abs(col_diff-np.median(col_diff))
            col_rmse=float(np.sqrt(np.mean(np.minimum(c_err,0.25)**2)))
        else:
            col_rmse=0.25
        joint=(1.0-color_weight)*(geo_obj/huber_delta)**2+color_weight*(col_rmse/0.15)**2
        return geo_rmse,float(np.sqrt(joint)),overlap
    initial,initial_obj,initial_overlap=score(T)
    converged=False
    iterations=0
    reason=None
    for i in range(max_iterations):
        moved,good,idx,_=matches(T)
        matched=moved[good]
        # Reject nearly planar/linear correspondence sets unless tangential color gradients exist.
        spread=np.linalg.svd(matched-matched.mean(axis=0),compute_uv=False)
        planar=spread[-1]<max(1e-6,spread[0]*.025)
        has_tex=bool(use_color and float(np.percentile(np.linalg.norm(tgt_grad[idx[good]],axis=1),75))>0.05)
        if planar and not has_tex:
            reason="Degenerate overlap geometry"
            break
        if use_plane:
            t_idx=idx[good]
            surf_mask=is_surface[t_idx]
            if int(np.count_nonzero(surf_mask))>=30:
                g_sub=good[surf_mask]
                ti_sub=t_idx[surf_mask]
                delta=_point_to_plane_step(
                    moved[g_sub],target[ti_sub],target_normals[ti_sub],
                    huber_delta=huber_delta,
                    src_luma=src_luma[g_sub] if use_color else None,
                    tgt_luma=tgt_luma[ti_sub] if use_color else None,
                    tgt_grad=tgt_grad[ti_sub] if use_color else None,
                    color_weight=color_weight if use_color else 0.0,
                )
            else:
                delta=rigid_fit(matched,target[t_idx])
        else:
            delta=rigid_fit(matched,target[idx[good]])
        candidate=delta@T
        step_shift=float(np.linalg.norm(transform_points(delta,center)-center))
        step_angle=float(np.degrees(Rotation.from_matrix(delta[:3,:3]).magnitude()))
        if iterations>=1 and step_shift<1e-4 and step_angle<0.01:
            converged=True
            break
        shift=float(np.linalg.norm(transform_points(candidate,center)-center))
        angle=float(np.degrees(Rotation.from_matrix(candidate[:3,:3]).magnitude()))
        if shift>max_shift or angle>max_rotation_deg:
            reason="Correction exceeds safety bounds"
            break
        previous_geo,previous_obj,_=score(T)
        updated_geo,updated_obj,overlap=score(candidate)
        if use_plane and not use_color and (updated_obj>previous_obj+1e-10 or overlap<min_overlap):
            delta=rigid_fit(matched,target[idx[good]])
            candidate=delta@T
            shift=float(np.linalg.norm(transform_points(candidate,center)-center))
            angle=float(np.degrees(Rotation.from_matrix(candidate[:3,:3]).magnitude()))
            if shift>max_shift or angle>max_rotation_deg:
                reason="Correction exceeds safety bounds"
                break
            updated_geo,updated_obj,overlap=score(candidate)
        if updated_obj>previous_obj+1e-10 or overlap<min_overlap:
            if iterations>=1 and overlap>=min_overlap and abs(updated_obj-previous_obj)<5e-5:
                converged=True
                break
            reason="Objective or overlap deteriorated"
            break
        T=candidate
        iterations=i+1
        if abs(previous_obj-updated_obj)<1e-6:
            converged=True
            break
    final,final_obj,final_overlap=score(T)
    improvement=(initial_obj-final_obj) if use_color else (initial-final)
    # Without independent checkpoints this is only a candidate, not an accepted
    # change. Even a converged candidate may be wrong in repetitive geometry.
    candidate_ok=bool(converged and reason is None and improvement>1e-5
                      and final_overlap>=initial_overlap-.02)
    return {"T_refined_reference_reference":T.tolist(),
            "method":("colored_point_to_plane" if use_color else ("point_to_plane" if use_plane else "point_to_point")),
            "initial_clipped_rmse_m":initial,"final_clipped_rmse_m":final,
            "initial_overlap":initial_overlap,"final_overlap":final_overlap,
            "center_shift_m":float(np.linalg.norm(transform_points(T,center)-center)),
            "rotation_deg":float(np.degrees(Rotation.from_matrix(T[:3,:3]).magnitude())),
            "iterations":iterations,"converged":converged,"candidate_ok":candidate_ok,
            "reason":reason,"requires_review":True}

def check_tags(result,source_tags,target_tags,original_alignment,threshold=.015):
    A=np.asarray(original_alignment,float)
    projection(np.eye(3),A)
    delta=np.asarray(result["T_refined_reference_reference"],float)
    projection(np.eye(3),delta)
    ids=sorted(set(source_tags)&set(target_tags))
    if len(ids)<3:
        raise ValueError("Require three shared marker IDs to evaluate candidate")
    before,after={},{}
    for k in ids:
        a,b=np.asarray(source_tags[k],float),np.asarray(target_tags[k],float)
        if a.shape!=(4,3) or b.shape!=(4,3) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Invalid marker corners")
        before[k]=float(np.sqrt(np.mean(np.sum((transform_points(A,a)-b)**2,axis=1))))
        after[k]=float(np.sqrt(np.mean(np.sum((transform_points(delta@A,a)-b)**2,axis=1))))
    # Guard against disrupting the original reference network, including
    # worsening the residual of any already-consistent marker.
    consistent=[k for k in ids if before[k]<=threshold]
    passed=len(consistent)>=3 and all(after[k]<=threshold and after[k]<=before[k]+.002 for k in consistent)
    return {**result,"tag_rmse_before_m":before,"tag_rmse_after_m":after,
            "marker_gate_passed":bool(passed),
            "candidate_ok":bool(result["candidate_ok"] and passed),
            "T_proposed_target_source":(delta@A).tolist()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_aligned",type=Path)
    parser.add_argument("target",type=Path)
    parser.add_argument("--source-tags",type=Path,required=True)
    parser.add_argument("--target-tags",type=Path,required=True)
    parser.add_argument("--alignment",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    def tags(p):
        d=json.loads(p.read_text())
        if d.get("units")!="m" or d.get("family")!="tag36h11":
            raise ValueError("Expected metric tag36h11 observations")
        return d["corners"]
    result=refine(read_cloud(args.source_aligned),read_cloud(args.target))
    A=json.loads(args.alignment.read_text())["T_target_source"]
    result=check_tags(result,tags(args.source_tags),tags(args.target_tags),A)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print("Candidate:",result["candidate_ok"],"| Manual review always required")
    return 0 if result["candidate_ok"] else 2

if __name__=="__main__":
    raise SystemExit(main())
