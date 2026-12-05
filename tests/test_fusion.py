import numpy as np
import pytest
from scanmerge3d.fusion import Volume,write_mesh

def test_observed_plane_and_export(tmp_path):
    vol=Volume([-.18,-.18,-1.12],[.18,.18,-.88],.02)
    depth=np.ones((64,64))
    confidence=np.full((64,64),2,dtype=np.uint8)
    K=np.array([[80.,0,31.5],[0,80.,31.5],[0,0,1.]])
    for _ in range(2):
        vol.integrate(depth,confidence,K,np.eye(4),(64,64),chunk=111)
    v,f=vol.mesh()
    assert len(f)>0
    assert np.max(np.abs(v[:,2]+1))<.001
    assert np.min(f)>=0 and np.max(f)<len(v)
    p=tmp_path/"mesh.ply";write_mesh(p,v,f)
    assert b"element face" in p.read_bytes()[:512]

def test_budget_and_unobserved():
    with pytest.raises(ValueError,match="budget"):
        Volume([0,0,0],[10,10,10],.005)
    vol=Volume([0,0,0],[.1,.1,.1],.02)
    with pytest.raises(ValueError,match="observed"):
        vol.mesh()
