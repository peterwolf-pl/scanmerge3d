import json
import numpy as np
import pytest
from scanmerge3d.compose import mask_mesh,compose
from scanmerge3d.assets import publish
from scanmerge3d.fusion import write_mesh
from scanmerge3d.tiles import sha

def box():
    return {"center_m":[0,0,0],"half_extents_m":[1,1,1],"rotation":np.eye(3).tolist()}

def test_mask_preserves_crossing_and_boundary():
    v=np.array([[0,0,0],[.5,0,0],[0,.5,0],[2,0,0],[2,1,0],[1,0,0]])
    f=np.array([[0,1,2],[0,2,3],[3,4,5],[0,1,5]])
    a,b,c=mask_mesh(v,f,[("press",box())])
    assert c=={"press":1}
    assert len(b)==3
    assert np.array_equal(a[b],v[f[1:]])

def test_invalid_box():
    m=box();m["rotation"][0][0]=2
    with pytest.raises(ValueError,match="rotation"):
        mask_mesh(np.eye(3),np.array([[0,1,2]]),[("press",m)])

def test_composition_reference_and_source_immutable(tmp_path):
    root=tmp_path/"workspace"
    cap=root/"captures"/"A.scanmerge";cap.mkdir(parents=True)
    (cap/"manifest.json").write_text('{"session_id":"fixture-reference"}')
    model=tmp_path/"model.usdz";model.write_bytes(b"synthetic asset bytes")
    points=[[0,0,0],[1,0,0],[0,1,0],[0,0,1],[.5,.4,.3],[.2,.7,.5],[.6,.1,.8]]
    pairs=[{"id":str(i),"model_xyz":p,"reference_xyz_m":p} for i,p in enumerate(points)]
    lm=tmp_path/"landmarks.json"
    lm.write_text(json.dumps({"object_id":"MKA-001","reference_session":"A.scanmerge","controls":pairs[:4],"checkpoints":pairs[4:]}))
    asset=publish(root,model,lm,"synthetic reviewed")
    source=tmp_path/"tiles";t=source/"tile-0-0-0";t.mkdir(parents=True)
    v=np.array([[0,0,0],[.5,0,0],[0,.5,0],[2,0,0],[2,1,0],[3,0,0]])
    f=np.array([[0,1,2],[3,4,5]])
    p=t/"mesh.ply";write_mesh(p,v,f);original=p.read_bytes()
    m={"schema_version":1,"state":"complete","reference":"A.scanmerge","sources":[{"name":"A.scanmerge","session_id":"fixture-reference"}],
       "tiles":[{"id":t.name,"state":"mesh","uri":t.name+"/mesh.ply","sha256":sha(p),"vertices":6,"triangles":2,"bounds_m":[[0,0,0],[3,1,1]]}]}
    (source/"tileset.json").write_text(json.dumps(m))
    spec={"review_note":"synthetic scene","objects":[{"object_id":"MKA-001","version":asset["version"],"mask":box(),"mask_review":"synthetic reviewed"}]}
    out=tmp_path/"composition"
    r=compose(root,source,spec,out)
    assert r["removed_triangles_by_object"]=={"MKA-001":1}
    assert p.read_bytes()==original
    assert (out/r["objects"][0]["uri"]).read_bytes()==model.read_bytes()
    assert r["room_tiles"][0]["triangles"]==1
    m["sources"][0]["session_id"]="different-reference"
    (source/"tileset.json").write_text(json.dumps(m))
    with pytest.raises(ValueError,match="reference mismatch"):
        compose(root,source,spec,tmp_path/"rejected")
