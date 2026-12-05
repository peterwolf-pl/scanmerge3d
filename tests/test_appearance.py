import json
import struct
import numpy as np
from scanmerge3d.capture import projection
from scanmerge3d.appearance import observations,linear_rgb,export
from scanmerge3d.uv_texture import estimate_exposure_gains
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

def test_uv_atlas_export_and_apriltag_mask(tmp_path):
    src=tmp_path/"synthetic.scanmerge";fixture(src)
    frames=sorted(src.glob("frame_*"))
    assert len(frames)==2
    # Frame 0 painted black with an AprilTag covering the center; frame 1 painted pure green unmasked.
    f0,f1=frames
    img0=np.zeros((64,64,3),np.uint8)
    assert cv2.imwrite(str(f0/"rgb.jpg"),img0)
    (f0/"apriltags.json").write_text(json.dumps({
        "schema_version":1,"family":"tag36h11","image_width":64,"image_height":64,
        "detections":[{"id":1,"corners_px":[[4,4],[60,4],[60,60],[4,60]]}],
    }))
    img1=np.zeros((64,64,3),np.uint8);img1[:,:,1]=220
    assert cv2.imwrite(str(f1/"rgb.jpg"),img1)
    tiles=tmp_path/"tiles";out=tmp_path/"uv_scene"
    run([src],tiles,[-.16,-.16,-1.08,.16,.16,-.92],.02,8)
    r=export(tiles,[src],out,mode="uv",atlas_size=128)
    assert r["appearance_mode"]=="uv"
    assert r["atlas_size"]==128
    assert sum(t["colored_texels"] for t in r["tiles"])>0
    tile_rec=next(t for t in r["tiles"] if t["colored_texels"]>0)
    glb=out/tile_rec["levels"][0]["uri"]
    b=glb.read_bytes();n=struct.unpack_from("<I",b,12)[0];doc=json.loads(b[20:20+n])
    assert "TEXCOORD_0" in doc["meshes"][0]["primitives"][0]["attributes"]
    bv=doc["bufferViews"][doc["images"][0]["bufferView"]]
    png_off=20+n+8+bv["byteOffset"]
    png_arr=cv2.imdecode(np.frombuffer(b[png_off:png_off+bv["byteLength"]],np.uint8),cv2.IMREAD_COLOR)
    assert png_arr is not None and png_arr.shape[:2]==(128,128)
    # Green channel on masked-overridden area must clearly dominate neutral gray/black.
    assert int(png_arr[:,:,1].max())>180

def test_exposure_harmonization():
    P=projection([[80,0,31.5],[0,80,31.5],[0,0,1]],np.eye(4))
    xs,ys=np.meshgrid(np.linspace(-.1,.1,20),np.linspace(-.1,.1,20))
    pts=np.column_stack([xs.ravel(),ys.ravel(),np.full(xs.size,-1.0)])
    normals=np.tile(np.array([[0.,0.,1.]]),(len(pts),1))
    d=np.ones((64,64),np.float32);c=np.full((64,64),2,dtype=np.uint8)
    # Frame 0: linear ~0.5 (sRGB ~188); Frame 1: linear ~0.25 (sRGB ~137).
    rgb0=np.full((64,64,3),188,np.uint8)
    rgb1=np.full((64,64,3),137,np.uint8)
    T=np.eye(4);m={"quality":{"sharpness":12}}
    from pathlib import Path
    frames=[(Path("f0"),m,None,T,P,64,64,()),(Path("f1"),m,None,T,P,64,64,())]
    data={Path("f0"):(d,c,rgb0),Path("f1"):(d,c,rgb1)}
    gains=estimate_exposure_gains(pts,normals,frames,.03,lambda fld,*_:data[fld],mask_tags=False)
    assert gains[1]>gains[0]*1.35
