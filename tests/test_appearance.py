import json
import struct
import numpy as np
from scanmerge3d.capture import projection
from scanmerge3d.appearance import observations,linear_rgb,export
from scanmerge3d.glb_tiles import write_glb
from scanmerge3d.tiles import run
from test_tiles import fixture
import cv2

def test_occlusion_and_depth_edges():
    P=projection([[80,0,31.5],[0,80,31.5],[0,0,1]],np.eye(4))
    v=np.array([[0,0,-1],[0,0,-1.2],[0,0,-.8],[0,0,1]])
    d=np.ones((64,64));c=np.full((64,64),2,dtype=np.uint8)
    rgb=np.zeros((64,64,3),dtype=np.uint8);rgb[:]=[255,128,0]
    ids,col,score=observations(v,P,d,c,rgb)
    assert ids.tolist()==[0]
    assert np.allclose(col[0],linear_rgb([255,128,0]))
    d[31,31]=.7
    assert len(observations(v,P,d,c,rgb)[0])==0

def test_glb_color(tmp_path):
    p=tmp_path/"a.glb";colors=np.array([[255,0,0,255],[0,255,0,255],[0,0,255,255]],np.uint8)
    write_glb(p,np.eye(3),np.array([[0,1,2]]),[0,0,0],colors)
    b=p.read_bytes();n=struct.unpack_from("<I",b,12)[0];doc=json.loads(b[20:20+n])
    assert doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]==2
    assert doc["accessors"][2]["normalized"]
    assert b[-12:]==colors.tobytes()
    assert struct.unpack_from("<I",b,20+n)[0]==len(b)-(28+n)

def test_export_color_scene(tmp_path):
    src=tmp_path/"synthetic.scanmerge";fixture(src)
    for folder in src.glob("frame_*"):
        img=np.zeros((64,64,3),np.uint8);img[:,:,2]=255
        assert cv2.imwrite(str(folder/"rgb.jpg"),img)
    tiles=tmp_path/"tiles";out=tmp_path/"colored"
    run([src],tiles,[-.16,-.16,-1.08,.16,.16,-.92],.02,8)
    r=export(tiles,[src],out)
    assert sum(t["colored_vertices"] for t in r["tiles"])>0
    assert all((out/t["observation_uri"]).is_file() for t in r["tiles"])
    assert len(r["frame_index"])==2
