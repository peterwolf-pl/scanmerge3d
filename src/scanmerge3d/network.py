"""Metric multi-session registration with robust global corner optimization."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .refinement_gate import diagnostic, metric_pose
from .registration import align_tags, transform_points

def _matrix(v):
    T = np.eye(4)
    T[:3,:3] = Rotation.from_rotvec(v[:3]).as_matrix()
    T[:3,3] = v[3:]
    return T

def _vector(T):
    return np.r_[Rotation.from_matrix(T[:3,:3]).as_rotvec(), T[:3,3]]

def register_network(sessions, reference, threshold_m=0.015):
    """Map all connected session coordinates to reference, without scale changes.

    Pairwise tag consensus creates graph edges. A maximum-quality spanning
    tree initializes poses; all accepted tag correspondences then jointly
    optimize the poses. Disconnected nodes are not assigned a transform.
    Residuals are relative consistency, not absolute surveyed accuracy.
    """
    if reference not in sessions or not np.isfinite(threshold_m) or threshold_m <= 0:
        raise ValueError("Invalid reference or threshold")
    if len(sessions) > 100:
        raise ValueError("Prototype limit: 100 sessions per optimization")
    ids = sorted(sessions)
    edges, rejected = [], []
    for a,b in combinations(ids,2):
        ca,cb = sessions[a],sessions[b]
        if len(set(ca)&set(cb)) < 3:
            continue
        try:
            fit = align_tags(ca,cb,threshold_m)
        except (ValueError,np.linalg.LinAlgError) as e:
            rejected.append({"a":a,"b":b,"reason":str(e)})
            continue
        tags = fit["inlier_ids"]
        pa = np.concatenate([np.asarray(ca[t],float) for t in tags])
        pb = np.concatenate([np.asarray(cb[t],float) for t in tags])
        edges.append({"a":a,"b":b,"T":np.asarray(fit["T_target_source"]),
                      "tags":tags,"pa":pa,"pb":pb,"rmse":fit["inlier_rmse_m"]})
    poses = {reference:np.eye(4)}
    # Prefer strong edges over simply taking the first available path.
    ranked = sorted(edges,key=lambda e:(-len(e["tags"]),e["rmse"],e["a"],e["b"]))
    while True:
        for e in ranked:
            a,b = e["a"],e["b"]
            if a in poses and b not in poses:
                poses[b] = poses[a] @ np.linalg.inv(e["T"])
                break
            if b in poses and a not in poses:
                poses[a] = poses[b] @ e["T"]
                break
        else:
            break
    connected = [e for e in edges if e["a"] in poses and e["b"] in poses]
    free = sorted(set(poses)-{reference})
    idx = {s:i for i,s in enumerate(free)}
    def unpack(x):
        return {reference:np.eye(4),**{s:_matrix(x[6*i:6*i+6]) for s,i in idx.items()}}
    def residual(x):
        p = unpack(x)
        return np.concatenate([(transform_points(p[e["a"]],e["pa"])-
                                transform_points(p[e["b"]],e["pb"])).ravel()
                               for e in connected])
    success = True
    evaluations = 0
    rejected_proposal = None
    rejection_reason = None
    if free:
        from scipy.sparse import lil_matrix
        # Each residual block depends on at most two session poses.
        sparsity = lil_matrix((sum(e["pa"].size for e in connected),6*len(free)),dtype=int)
        row = 0
        for e in connected:
            n = e["pa"].size
            for s in (e["a"],e["b"]):
                if s in idx:
                    i = idx[s]
                    sparsity[row:row+n,6*i:6*i+6] = 1
            row += n
        x0 = np.concatenate([_vector(poses[s]) for s in free])
        opt = least_squares(residual,x0,jac_sparsity=sparsity.tocsr(),
                            loss="soft_l1",f_scale=threshold_m/2,max_nfev=200,
                            ftol=1e-8,xtol=1e-8,gtol=1e-8)
        evaluations = int(opt.nfev)
        success = bool(opt.success)
        if success and np.isfinite(opt.x).all():
            try:
                candidate = unpack(opt.x)
                for T in candidate.values():
                    metric_pose(T)
                poses = candidate
            except (ValueError, np.linalg.LinAlgError) as exc:
                success = False
                rejection_reason = f"Optimizer produced invalid SE(3) pose: {exc}"
                rejected_proposal = {"x": diagnostic(opt.x)}
        else:
            success = False
            rejection_reason = "Network optimizer did not converge" if np.isfinite(opt.x).all() else "Network optimizer produced non-finite parameters"
            rejected_proposal = {"x": diagnostic(opt.x)}
    diagnostics = []
    for e in connected:
        delta = (transform_points(poses[e["a"]],e["pa"])-
                 transform_points(poses[e["b"]],e["pb"])).reshape(-1,4,3)
        tag_errors = np.sqrt(np.mean(np.sum(delta**2,axis=2),axis=1))
        g_rmse = float(np.sqrt(np.mean(tag_errors**2)))
        m_rmse = float(np.max(tag_errors))
        consistent = bool(np.isfinite(g_rmse) and np.isfinite(m_rmse) and m_rmse <= threshold_m)
        diagnostics.append({"a":e["a"],"b":e["b"],"inlier_tags":e["tags"],
                            "pairwise_rmse_m":e["rmse"],
                            "global_rmse_m":g_rmse,
                            "max_tag_rmse_m":m_rmse,
                            "consistent":consistent})
    for T in poses.values():
        metric_pose(T)
    disconnected = sorted(set(ids)-set(poses))
    ready = bool(free and success and not disconnected and all(d["consistent"] for d in diagnostics))
    if not ready and rejection_reason is None:
        if disconnected:
            rejection_reason = "Disconnected sessions: " + ", ".join(disconnected)
        elif not free:
            rejection_reason = "No connected non-reference sessions"
        elif any(not d["consistent"] for d in diagnostics):
            rejection_reason = "Inconsistent tag loop exceeding threshold"
    out = {"reference":reference,"units":"m","T_reference_session":{s:T.tolist() for s,T in poses.items()},
           "disconnected":disconnected,"edges":diagnostics,"rejected_pairs":rejected,
           "optimizer_converged":success,"optimizer_evaluations":evaluations,"ready_for_export":ready,
           "threshold_m":threshold_m}
    if rejection_reason is not None:
        out["rejection_reason"] = rejection_reason
    if rejected_proposal is not None:
        out["rejected_network_proposal"] = rejected_proposal
    return out

def read_observation(path):
    data = json.loads(Path(path).read_text())
    if data.get("units")!="m" or data.get("family")!="tag36h11":
        raise ValueError("Expected metric tag36h11 observations")
    return data["corners"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("sessions",type=Path,nargs="+")
    parser.add_argument("--threshold-mm",type=float,default=15)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    paths = [args.reference,*args.sessions]
    if len({p.stem for p in paths}) != len(paths):
        parser.error("Observation filenames must have distinct stems")
    result = register_network({p.stem:read_observation(p) for p in paths},args.reference.stem,args.threshold_mm/1000)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print("Connected:",len(result["T_reference_session"]),"Disconnected:",len(result["disconnected"]),
          "Ready:",result["ready_for_export"])
    return 0 if result["ready_for_export"] else 2

if __name__=="__main__":
    raise SystemExit(main())
