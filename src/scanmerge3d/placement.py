"""Explicit object-to-reference similarity transform with independent checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def _points(values):
    p=np.asarray(values,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
        raise ValueError("Expected finite Nx3 points")
    return p


def place(controls, checkpoints, threshold_m=.015, scale_bounds=(.001,1000.), metric=False):
    """Fit paired landmarks, never use withheld checkpoints for fitting.

    Source coordinates are numeric units of the exported asset; reference
    coordinates are meters in the chosen registered ARKit reference frame.
    T_reference_model maps actual model coordinates, not camera-pose space.
    """
    if not np.isfinite(threshold_m) or threshold_m<=0:
        raise ValueError("Invalid error threshold")
    if len(controls)<4 or len(checkpoints)<3:
        raise ValueError("Require at least four control and three withheld points")
    records=[*controls,*checkpoints]
    ids=[str(p["id"]) for p in records]
    if any(not x for x in ids) or len(set(ids))!=len(ids):
        raise ValueError("Landmark IDs must be unique and disjoint")
    a,b=_points([p["model_xyz"] for p in controls]),_points([p["reference_xyz_m"] for p in controls])
    ca,cb=_points([p["model_xyz"] for p in checkpoints]),_points([p["reference_xyz_m"] for p in checkpoints])
    # Prevent exact reuse of a fitted point as a supposed independent checkpoint.
    for p,q in ((a,ca),(b,cb)):
        if len(np.unique(np.vstack((p,q)),axis=0))!=len(p)+len(q):
            raise ValueError("Duplicate physical landmarks")
    ac,bc=a-a.mean(0),b-b.mean(0)
    for p in (ac,bc):
        s=np.linalg.svd(p,compute_uv=False)
        if s[0]<=1e-12 or s[-1]<s[0]*.02:
            raise ValueError("Control landmarks need noncoplanar spatial coverage")
    u,d,vt=np.linalg.svd(ac.T@bc)
    sign=np.ones(3)
    sign[-1]=np.sign(np.linalg.det(vt.T@u.T))
    R=vt.T@np.diag(sign)@u.T
    scale=1. if metric else float(np.dot(d,sign)/np.sum(ac*ac))
    lower,upper=scale_bounds
    if not 0<lower<=upper or not lower<=scale<=upper:
        raise ValueError("Scale outside permitted range")
    T=np.eye(4);T[:3,:3]=scale*R;T[:3,3]=b.mean(0)-scale*R@a.mean(0)
    def errors(source,target):
        return np.linalg.norm(source@T[:3,:3].T+T[:3,3]-target,axis=1)
    fit,check=errors(a,b),errors(ca,cb)
    # A pass is a placement candidate, not an absolute survey certificate.
    return {"T_reference_model":T.tolist(),"scale_m_per_model_unit":scale,
            "metric_scale_locked":bool(metric),"threshold_m":threshold_m,
            "control_rmse_m":float(np.sqrt(np.mean(fit**2))),
            "checkpoint_rmse_m":float(np.sqrt(np.mean(check**2))),
            "control_errors_m":dict(zip(ids[:len(a)],map(float,fit))),
            "checkpoint_errors_m":dict(zip(ids[len(a):],map(float,check))),
            "candidate_ok":bool(max(fit)<=threshold_m and max(check)<=threshold_m),
            "requires_review":True}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset",type=Path)
    parser.add_argument("landmarks",type=Path)
    parser.add_argument("--threshold-mm",type=float,default=15.)
    parser.add_argument("--metric",action="store_true",help="Lock scale to 1 only for verified metric assets")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    data=json.loads(args.landmarks.read_text())
    for name in ("object_id","reference_session"):
        if not isinstance(data.get(name),str) or not data[name].strip():
            parser.error("Missing "+name)
    if args.asset.suffix.lower() not in {".usdz",".obj",".ply",".glb"} or not args.asset.is_file():
        parser.error("Expected an existing model asset")
    result=place(data["controls"],data["checkpoints"],args.threshold_mm/1000,metric=args.metric)
    result.update({"schema_version":1,"object_id":data["object_id"],"reference_session":data["reference_session"],
                   "asset_name":args.asset.name,"asset_sha256":digest(args.asset),
                   "landmarks_sha256":digest(args.landmarks),"coordinates":"reference ARKit session, meters"})
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print("Placement candidate:",result["candidate_ok"],"| Manual review required")
    return 0 if result["candidate_ok"] else 2

if __name__=="__main__":
    raise SystemExit(main())
