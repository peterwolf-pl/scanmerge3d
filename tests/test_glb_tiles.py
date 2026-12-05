import json
import struct
import numpy as np
import pytest
from scanmerge3d.glb_tiles import write_glb,export
from scanmerge3d.tiles import run
from test_tiles import fixture

def test_glb_header_and_positions(tmp_path):
    p=tmp_path/'tile.glb'
    v=np.array([[10,20,30],[11,20,30],[10,21,30]])
    write_glb(p,v,np.array([[0,1,2]]),[10,20,30])
    b=p.read_bytes(); magic,version,size=struct.unpack_from('<4sII',b)
    assert (magic,version,size)==(b'glTF',2,len(b))
    n,kind=struct.unpack_from('<I4s',b,12);assert kind==b'JSON'
    doc=json.loads(b[20:20+n]);assert doc['nodes'][0]['translation']==[10,20,30]
    offset=20+n; n,kind=struct.unpack_from('<I4s',b,offset);assert kind==b'BIN\0'
    assert np.frombuffer(b,dtype='<f4',count=9,offset=offset+8).reshape(-1,3).tolist()==[[0,0,0],[1,0,0],[0,1,0]]
    assert np.frombuffer(b,dtype='<u4',count=3,offset=offset+8+36).tolist()==[0,1,2]

def test_export_catalogue(tmp_path):
    src=tmp_path/'synthetic.scanmerge';fixture(src)
    tiles=tmp_path/'tiles';out=tmp_path/'scene'
    r=run([src],tiles,[-.16,-.16,-1.08,.16,.16,-.92],.02,8)
    result=export(tiles,out,'Museum','Ground','Workshop')
    assert result['scene']['room']=='Workshop'
    assert sum(t.get('triangles',0) for t in result['tiles'])==r['triangles']
    assert len(list(out.glob('*.glb')))==4
    with pytest.raises(ValueError,match='new output'):export(tiles,out)
