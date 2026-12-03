import numpy as np
from scanmerge3d.refine import refine,check_tags

def test_small_translation_and_marker_gate():
    rng=np.random.default_rng(42)
    target=rng.uniform(-.7,.7,(1200,3))
    shift=np.array([.008,-.006,.004])
    source=target+shift
    r=refine(source,target)
    assert r["candidate_ok"]
    assert np.allclose(np.array(r["T_refined_reference_reference"])[:3,3],-shift,atol=1e-4)
    square=np.array([[0,0,0],[.1,0,0],[.1,.1,0],[0,.1,0]])
    tags={str(i):square+[i*.3,0,0] for i in range(3)}
    gated=check_tags(r,tags,tags,np.eye(4))
    assert not gated["marker_gate_passed"]
    assert not gated["candidate_ok"]

def test_planar_rejected():
    rng=np.random.default_rng(3)
    target=np.c_[rng.uniform(-1,1,(200,2)),np.zeros(200)]
    r=refine(target,target)
    assert not r["candidate_ok"]
    assert "Degenerate" in r["reason"]
