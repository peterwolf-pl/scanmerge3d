import json
import numpy as np
import pytest
from scanmerge3d.ogc_tiles import z_bounds,hierarchy,export
from scanmerge3d.glb_tiles import write_glb
from scanmerge3d.tiles import sha

def test_bounds_rotation():
    assert np.array_equal(z_bounds([[1,2,3],[4,5,6]]),[[1,-6,2],[4,-3,5]])

def test_hierarchy():
    nodes=[("a.glb",np.array([[0,0,0],[1,1,1]])),("b.glb",np.array([[10,0,0],[11,1,1]]))]
    root=hierarchy(nodes)
    assert root["geometricError"]>0
    assert {c["content"]["uri"] for c in root["children"]}=={"a.glb","b.glb"}
    assert all(c["geometricError"]==0 for c in root["children"])

def test_export(tmp_path):
    p=tmp_path/"scene";p.mkdir()
    name="tile-0-0-0-lod0.glb";asset=p/name
    write_glb(asset,np.array([[0,0,0],[1,0,0],[0,1,0]]),np.array([[0,1,2]]),[0,0,0])
    data={"schema_version":1,"format":"scanmerge-streaming-catalogue","reference":"fixture",
          "tiles":[{"bounds_m":[[0,0,0],[1,1,0]],"levels":[{"level":0,"uri":name,"bytes":asset.stat().st_size,"sha256":sha(asset)}]}]}
    (p/"scene.json").write_text(json.dumps(data))
    out=tmp_path/"ogc"
    result=export(p,out)
    assert result["asset"]["version"]=="1.1"
    assert result["root"]["content"]["uri"]=="content/"+name
    assert (out/"content"/name).read_bytes()==asset.read_bytes()
    with asset.open("ab") as f:f.write(b"x")
    with pytest.raises(ValueError,match="integrity"):export(p,tmp_path/"bad")
