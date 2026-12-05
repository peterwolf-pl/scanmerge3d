import json
import numpy as np
import pytest
from scanmerge3d.assets import publish,list_assets

def test_publish_preserves_versions(tmp_path):
    p=tmp_path/"captures"/"reference.scanmerge";p.mkdir(parents=True)
    (p/"manifest.json").write_text('{"session_id":"fixture-reference"}')
    a=tmp_path/"machine.glb";a.write_bytes(b"synthetic fixture bytes, not a real GLB")
    landmarks=tmp_path/"landmarks.json"
    points=[[0,0,0],[1,0,0],[0,1,0],[0,0,1],[.5,.4,.3],[.2,.7,.5],[.6,.1,.8]]
    pairs=[{"id":str(i),"model_xyz":v,"reference_xyz_m":(np.array(v)+[1,2,3]).tolist()} for i,v in enumerate(points)]
    data={"object_id":"MKA-001","reference_session":"reference.scanmerge","controls":pairs[:4],"checkpoints":pairs[4:]}
    landmarks.write_text(json.dumps(data))
    first=publish(tmp_path,a,landmarks,"synthetic review")
    second=publish(tmp_path,a,landmarks,"synthetic second review")
    assert first["version"]!=second["version"]
    assert len(list_assets(tmp_path))==2
    assert (tmp_path/"objects"/"MKA-001"/first["version"]/"model.glb").read_bytes()==a.read_bytes()
    assert not first["room_geometry_replaced"]
    data["checkpoints"][0]["reference_xyz_m"][0]+=1
    landmarks.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="gates"):
        publish(tmp_path,a,landmarks,"synthetic rejected")
    assert len(list_assets(tmp_path))==2
