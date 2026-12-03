import numpy as np
import pytest
from scanmerge3d.lod import simplify,export_lod
from scanmerge3d.tiles import run
from test_tiles import fixture

def test_boundary_preserved_and_reduction():
    n=21
    v=np.array([[i/20,j/20,.5] for i in range(n) for j in range(n)])
    f=[]
    for i in range(n-1):
        for j in range(n-1):
            a=i*n+j
            f.extend([[a,a+n,a+1],[a+1,a+n,a+n+1]])
    f=np.array(f)
    a,b,e=simplify(v,f,[[0,0,0],[1,1,1]],.15)
    assert len(b)<len(f)
    assert e<=np.sqrt(3)*.15
    boundary=v[(v[:,0]==0)|(v[:,0]==1)|(v[:,1]==0)|(v[:,1]==1)]
    assert all(np.any(np.all(a==p,axis=1)) for p in boundary)
    assert b.min()>=0 and b.max()<len(a)

def test_export_preserves_original(tmp_path):
    src=tmp_path/"synthetic.scanmerge";fixture(src)
    tiles=tmp_path/"tiles"; out=tmp_path/"scene"
    run([src],tiles,[-.16,-.16,-1.08,.16,.16,-.92],.02,8)
    result=export_lod(tiles,out,"MKA","Ground","Workshop")
    assert result["format"]=="scanmerge-streaming-catalogue"
    assert len(result["tiles"])==4
    for t in result["tiles"]:
        assert t["levels"][0]["level"]==0
        assert (out/t["levels"][0]["uri"]).exists()
    assert (tiles/"tileset.json").exists()
