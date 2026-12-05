import numpy as np
from scanmerge3d.network import register_network
from scanmerge3d.registration import transform_points

def _fixture():
    square=np.array([[0,0,0],[.1,0,0],[.1,.1,0],[0,.1,0]])
    tags={str(i):square+[i*.4,(i%3)*.6,(i%2)*.3] for i in range(9)}
    T=np.eye(4); T[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]; T[:3,3]=[2,1,-.4]
    U=np.eye(4); U[:3,3]=[-1,.3,2]
    a={k:tags[k] for k in map(str,range(3))}
    b={k:transform_points(np.linalg.inv(T),tags[k]) for k in map(str,range(6))}
    c={k:transform_points(np.linalg.inv(U),tags[k]) for k in map(str,range(3,6))}
    return a,b,c,T,U

def test_indirect_alignment():
    a,b,c,T,U=_fixture()
    r=register_network({"A":a,"B":b,"C":c},"A")
    assert r["ready_for_export"]
    assert np.allclose(r["T_reference_session"]["B"],T,atol=1e-8)
    assert np.allclose(r["T_reference_session"]["C"],U,atol=1e-8)
    assert len(r["edges"])==2

def test_disconnected_not_exportable():
    a,b,c,T,U=_fixture()
    r=register_network({"A":a,"B":b,"C":c,"D":{"99":a["0"]}},"A")
    assert r["disconnected"]==["D"]
    assert "D" not in r["T_reference_session"]
    assert not r["ready_for_export"]

def test_inconsistent_loop_is_flagged():
    a,b,c,T,U=_fixture()
    # Independent shared tags for each edge, with one incompatible loop closure.
    for i in range(3):
        k=str(i+6)
        a[k]=a[str(i)]+[0,2,0]
        c[k]=transform_points(np.linalg.inv(U),a[k]+[.4,0,0])
    r=register_network({"A":a,"B":b,"C":c},"A")
    assert len(r["edges"])==3
    assert not r["ready_for_export"]
    assert any(not e["consistent"] for e in r["edges"])
