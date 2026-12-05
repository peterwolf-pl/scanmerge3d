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

def refine(source,target,max_distance=.04,trim=.8,max_iterations=40,
           max_shift=.03,max_rotation_deg=2.,min_overlap=.3):
    source,target=np.asarray(source,float),np.asarray(target,float)
    if any(p.ndim!=2 or p.shape[1]!=3 or len(p)<30 or not np.isfinite(p).all()
           for p in (source,target)):
        raise ValueError("Need at least 30 finite points per cloud")
    if not (0<max_distance<=.2 and .5<=trim<=1 and 0<min_overlap<=1
            and 0<max_shift<=.2 and 0<max_rotation_deg<=10 and 1<=max_iterations<=100):
        raise ValueError("Invalid refinement settings")
    tree=cKDTree(target)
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
        d,_=tree.query(transform_points(M,source),k=1)
        return float(np.sqrt(np.mean(np.minimum(d,max_distance)**2))),float(np.mean(d<=max_distance))
    initial,initial_overlap=score(T)
    converged=False
    iterations=0
    reason=None
    for i in range(max_iterations):
        moved,good,idx,_=matches(T)
        matched=moved[good]
        # Reject nearly planar/linear correspondence sets for this initial
        # point-to-point implementation; otherwise sliding may be ambiguous.
        spread=np.linalg.svd(matched-matched.mean(axis=0),compute_uv=False)
        if spread[-1]<max(1e-6,spread[0]*.025):
            reason="Degenerate overlap geometry"
            break
        delta=rigid_fit(matched,target[idx[good]])
        candidate=delta@T
        shift=float(np.linalg.norm(transform_points(candidate,center)-center))
        angle=float(np.degrees(Rotation.from_matrix(candidate[:3,:3]).magnitude()))
        if shift>max_shift or angle>max_rotation_deg:
            reason="Correction exceeds safety bounds"
            break
        previous,_=score(T)
        updated,overlap=score(candidate)
        if updated>previous+1e-10 or overlap<min_overlap:
            reason="Objective or overlap deteriorated"
            break
        T=candidate
        iterations=i+1
        if abs(previous-updated)<1e-6:
            converged=True
            break
    final,final_overlap=score(T)
    improvement=initial-final
    # Without independent checkpoints this is only a candidate, not an accepted
    # change. Even a converged candidate may be wrong in repetitive geometry.
    candidate_ok=bool(converged and reason is None and improvement>1e-5
                      and final_overlap>=initial_overlap-.02)
    return {"T_refined_reference_reference":T.tolist(),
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
