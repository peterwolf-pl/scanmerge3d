import json
import numpy as np
import pytest
from scanmerge3d.tiles import extend_tiles, plan_tiles,select_faces,visible,run
from scanmerge3d.capture import projection

def test_ownership():
    _,shape,tiles=plan_tiles([0,0,0,.32,.16,.16],.02,8)
    v=np.array([[8,0,0],[8,1,0],[8,0,1]],float)
    f=np.array([[0,1,2]])
    owned=[len(select_faces(v,f,t['lo'],t['hi'],shape)[1]) for t in tiles]
    assert owned==[0,1]

def test_frustum():
    P=projection(np.array([[80.,0,31.5],[0,80.,31.5],[0,0,1.]]),np.eye(4))
    assert visible(P,64,64,[-.1,-.1,-1.1],[.1,.1,-.9],.08)
    assert not visible(P,64,64,[10,10,-1],[11,11,-.9],.08)
    assert not visible(P,64,64,[-1,-1,1],[1,1,2],.08)

def fixture(root):
    root.mkdir()
    (root/'manifest.json').write_text(json.dumps({'schema_version':1,'session_id':'synthetic','state':'complete','frame_count':2}))
    for i in range(2):
        folder=root/f'frame_{i:08d}';folder.mkdir()
        np.ones((64,64),dtype='<f4').tofile(folder/'depth.f32le')
        np.full((64,64),2,dtype='u1').tofile(folder/'confidence.u8')
        meta={'intrinsics':[[80,0,31.5],[0,80,31.5],[0,0,1]],'T_arkit_camera':np.eye(4).tolist(),
              'rgb_width':64,'rgb_height':64,
              'depth':{'file':'depth.f32le','width':64,'height':64,'bytes_per_pixel':4},
              'confidence':{'file':'confidence.u8','width':64,'height':64,'bytes_per_pixel':1}}
        (folder/'frame.json').write_text(json.dumps(meta))

def test_tile_resume(tmp_path):
    src=tmp_path/'synthetic.scanmerge';fixture(src)
    dst=tmp_path/'output'
    kwargs={'bounds':[-.16,-.16,-1.08,.16,.16,-.92],'voxel':.02,'cells':8}
    r=run([src],dst,**kwargs)
    assert r['triangles']>0
    assert len(r['tiles'])==4
    assert run([src],dst,**kwargs)==r
    with pytest.raises(ValueError,match='changed'):
        run([src],dst,**{**kwargs,'min_weight':3})
    tile=next(t for t in r['tiles'] if t['state']=='mesh')
    with (dst/tile['uri']).open('ab') as f:f.write(b'bad')
    with pytest.raises(ValueError,match='checksum'):
        run([src],dst,**kwargs)


def test_extend_tiles_reuses_untouched_tiles(tmp_path):
    src1=tmp_path/'s1.scanmerge'; fixture(src1)
    src2=tmp_path/'s2.scanmerge'; src2.mkdir()
    (src2/'manifest.json').write_text(json.dumps({'schema_version':1,'session_id':'syn2','state':'complete','frame_count':2}))
    T2=np.eye(4); T2[0,3]=2.0 # far right in +X, does not touch s1's negative-X tiles
    for i in range(2):
        folder=src2/f'frame_{i:08d}'; folder.mkdir()
        np.ones((64,64),dtype='<f4').tofile(folder/'depth.f32le')
        np.full((64,64),2,dtype='u1').tofile(folder/'confidence.u8')
        meta={'intrinsics':[[80,0,31.5],[0,80,31.5],[0,0,1]],'T_arkit_camera':T2.tolist(),
              'rgb_width':64,'rgb_height':64,
              'depth':{'file':'depth.f32le','width':64,'height':64,'bytes_per_pixel':4},
              'confidence':{'file':'confidence.u8','width':64,'height':64,'bytes_per_pixel':1}}
        (folder/'frame.json').write_text(json.dumps(meta))
    base_dir=tmp_path/'tiles_base'
    r1=run([src1],base_dir,bounds=[-.16,-.16,-1.08,.16,.16,-.92],voxel=.02,cells=8)
    assert r1['triangles']>0
    ext_dir=tmp_path/'tiles_ext'
    net={'ready_for_export':True,'reference':'s1.scanmerge',
         'T_reference_session':{'s1.scanmerge':np.eye(4).tolist(),'s2.scanmerge':np.eye(4).tolist()}}
    r2=extend_tiles(base_dir,[src1,src2],ext_dir,bounds=[-.16,-.16,-1.08,2.2,.16,-.92],network=net)
    assert r2['reused_tiles']==2
    assert r2['recomputed_tiles']>0
    assert r2['triangles']>r1['triangles']
