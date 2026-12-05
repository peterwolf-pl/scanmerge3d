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

def test_point_to_plane_surface_icp():
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(7)
    u,v=rng.uniform(0.,1.,(2,350))
    wall_xy=np.column_stack([u,v,np.zeros(350)])
    u2,v2=rng.uniform(0.,1.,(2,350))
    wall_xz=np.column_stack([u2,np.zeros(350),v2])
    u3,v3=rng.uniform(0.,1.,(2,350))
    wall_yz=np.column_stack([np.zeros(350),u3,v3])
    target=np.vstack([wall_xy,wall_xz,wall_yz])
    T_true=np.eye(4)
    T_true[:3,:3]=Rotation.from_euler("xyz",[0.8,-1.0,0.6],degrees=True).as_matrix()
    T_true[:3,3]=[0.008,-0.006,0.005]
    source=(target@T_true[:3,:3].T)+T_true[:3,3]
    r=refine(source,target)
    assert r["method"]=="point_to_plane"
    assert r["candidate_ok"]
    T_est=np.array(r["T_refined_reference_reference"])
    assert np.allclose(T_est@T_true,np.eye(4),atol=5e-4)

def test_huber_outlier_robustness():
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(11)
    u,v=rng.uniform(0.,1.,(2,350))
    wall_xy=np.column_stack([u,v,np.zeros(350)])
    u2,v2=rng.uniform(0.,1.,(2,350))
    wall_xz=np.column_stack([u2,np.zeros(350),v2])
    u3,v3=rng.uniform(0.,1.,(2,350))
    wall_yz=np.column_stack([np.zeros(350),u3,v3])
    target=np.vstack([wall_xy,wall_xz,wall_yz])
    T_true=np.eye(4)
    T_true[:3,:3]=Rotation.from_euler("xyz",[0.5,-0.7,0.4],degrees=True).as_matrix()
    T_true[:3,3]=[0.006,-0.005,0.004]
    source=(target@T_true[:3,:3].T)+T_true[:3,3]
    # Inject 8% outlier spikes along Z
    out_idx=rng.choice(len(source),size=len(source)//12,replace=False)
    source[out_idx,2]+=0.032
    r=refine(source,target)
    assert r["method"]=="point_to_plane"
    assert r["candidate_ok"]
    T_est=np.array(r["T_refined_reference_reference"])
    assert np.allclose((T_est@T_true)[:3,3],0.0,atol=1.5e-3)

def test_colored_icp_planar_wall():
    xs,ys=np.meshgrid(np.linspace(0.,1.,35),np.linspace(0.,1.,35))
    target=np.column_stack([xs.ravel(),ys.ravel(),np.zeros(xs.size)])
    def tex_rgb(p):
        lum=0.5+0.45*np.sin(2*np.pi*2.0*p[:,0])*np.cos(2*np.pi*2.0*p[:,1])
        u8=np.rint(np.clip(lum,0,1)*255).astype(np.uint8)
        return np.column_stack([u8,u8,u8])
    shift=np.array([0.015,-0.012,0.0])
    source=target+shift
    src_colors=tex_rgb(target)
    tgt_colors=tex_rgb(target)
    r=refine(source,target,max_distance=0.05,src_colors=src_colors,tgt_colors=tgt_colors,color_weight=0.2)
    assert r["method"]=="colored_point_to_plane"
    assert r["candidate_ok"]
    T_est=np.array(r["T_refined_reference_reference"])
    assert np.allclose(T_est[:3,3],-shift,atol=2e-3)
