import numpy as np
import pytest
from scanmerge3d.placement import place

def fixture():
    source=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[.5,.4,.3],[.2,.7,.5],[.6,.1,.8]])
    R=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    target=2*source@R.T+[3,4,5]
    pairs=[{"id":str(i),"model_xyz":a,"reference_xyz_m":b} for i,(a,b) in enumerate(zip(source,target))]
    return pairs[:4],pairs[4:]

def test_similarity_and_withheld_points():
    a,b=fixture()
    r=place(a,b)
    assert r["candidate_ok"]
    assert r["scale_m_per_model_unit"]==pytest.approx(2)
    assert r["checkpoint_rmse_m"]<1e-10
    assert not place(a,b,metric=True)["candidate_ok"]

def test_bad_checkpoint_does_not_change_fit():
    a,b=fixture()
    expected=place(a,b)
    b[0]["reference_xyz_m"]=b[0]["reference_xyz_m"]+[.1,0,0]
    r=place(a,b)
    assert not r["candidate_ok"]
    assert np.allclose(r["T_reference_model"],expected["T_reference_model"])

def test_duplicate_and_planar_rejected():
    a,b=fixture()
    with pytest.raises(ValueError,match="unique"):
        place(a,[a[0],*b[1:]])
    a[3]["model_xyz"]=[.4,.4,0]
    with pytest.raises(ValueError,match="noncoplanar"):
        place(a,b)
