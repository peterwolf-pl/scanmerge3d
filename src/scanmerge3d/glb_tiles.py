"""Convert completed TSDF PLY tiles to independent, self-contained GLB files."""
import argparse
import json
import os
import re
import shutil
import struct
from pathlib import Path
from uuid import uuid4
import numpy as np
from .tiles import atomic_json,sha

TILE_ID=re.compile(r'tile-\d+-\d+-\d+')
FACE=np.dtype([('n','u1'),('indices','<i4',(3,))])


def read_mesh(path):
    with Path(path).open('rb') as f:
        lines=[]
        for _ in range(32):
            line=f.readline(512).strip()
            if not line: raise ValueError('Invalid PLY header')
            lines.append(line)
            if line==b'end_header': break
        if lines[:2]!=[b'ply',b'format binary_little_endian 1.0'] or lines[-1]!=b'end_header':
            raise ValueError('Unsupported PLY encoding')
        elements=[l for l in lines if l.startswith(b'element ')]
        props=[l for l in lines if l.startswith(b'property ')]
        if len(elements)!=2 or not elements[0].startswith(b'element vertex ') or not elements[1].startswith(b'element face ') or props!=[b'property float x',b'property float y',b'property float z',b'property list uchar int vertex_indices']:
            raise ValueError('Unsupported mesh layout')
        nv,nf=[int(l.split()[-1]) for l in elements]
        if not (0<nv<=24_000_000 and 0<nf<=40_000_000): raise ValueError('Mesh count outside limits')
        if os.fstat(f.fileno()).st_size!=f.tell()+nv*12+nf*FACE.itemsize:
            raise ValueError('Mesh file length mismatch')
        v=np.fromfile(f,dtype='<f4',count=nv*3).reshape(-1,3)
        faces=np.fromfile(f,dtype=FACE,count=nf)
        if np.any(faces['n']!=3): raise ValueError('Nontriangular face')
        return v,faces['indices']


def write_glb(path,vertices,faces,origin,colors=None,uvs=None,texture_png=None):
    vertices,faces,origin=np.asarray(vertices),np.asarray(faces),np.asarray(origin,float)
    if vertices.ndim!=2 or vertices.shape[1]!=3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError('Invalid vertices')
    if faces.ndim!=2 or faces.shape[1]!=3 or not len(faces) or not np.issubdtype(faces.dtype,np.integer) or faces.min()<0 or faces.max()>=len(vertices):
        raise ValueError('Invalid triangle indices')
    if origin.shape!=(3,) or not np.isfinite(origin).all(): raise ValueError('Invalid tile origin')
    local=np.asarray(vertices-origin,dtype='<f4')
    if not np.isfinite(local).all(): raise ValueError('Invalid local positions')
    idx=np.asarray(faces,dtype='<u4').ravel()
    vbytes=local.nbytes; ibytes=idx.nbytes
    doc={'asset':{'version':'2.0','generator':'ScanMerge3D'},'scene':0,
         'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0,'translation':origin.tolist()}],
         'meshes':[{'primitives':[{'attributes':{'POSITION':0},'indices':1,'material':0,'mode':4}]}],
         'materials':[{'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[.72,.72,.72,1.], 'metallicFactor':0.,'roughnessFactor':1.}}],
         'buffers':[{'byteLength':vbytes+ibytes}],
         'bufferViews':[{'buffer':0,'byteOffset':0,'byteLength':vbytes,'target':34962},
                        {'buffer':0,'byteOffset':vbytes,'byteLength':ibytes,'target':34963}],
         'accessors':[{'bufferView':0,'componentType':5126,'count':len(local),'type':'VEC3',
                       'min':local.min(0).tolist(),'max':local.max(0).tolist()},
                      {'bufferView':1,'componentType':5125,'count':len(idx),'type':'SCALAR'}]}
    extra_chunks=[]
    offset=vbytes+ibytes
    if colors is not None:
        # glTF COLOR_0 is linear RGB; normalized RGBA8 keeps buffer alignment.
        colors=np.asarray(colors)
        if colors.shape!=(len(local),4) or colors.dtype!=np.uint8:
            raise ValueError('Expected linear RGBA8 per vertex')
        color_bytes=colors.tobytes()
        bv_idx=len(doc['bufferViews'])
        acc_idx=len(doc['accessors'])
        doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':len(color_bytes),'target':34962})
        doc['accessors'].append({'bufferView':bv_idx,'componentType':5121,'normalized':True,'count':len(local),'type':'VEC4'})
        doc['meshes'][0]['primitives'][0]['attributes']['COLOR_0']=acc_idx
        doc['materials'][0]['pbrMetallicRoughness']['baseColorFactor']=[1.,1.,1.,1.]
        extra_chunks.append(color_bytes)
        offset+=len(color_bytes)
    if uvs is not None or texture_png is not None:
        if uvs is None or texture_png is None:
            raise ValueError('Provide both uvs and texture_png for textured GLB')
        uv_arr=np.asarray(uvs,dtype='<f4')
        if uv_arr.shape!=(len(local),2) or not np.isfinite(uv_arr).all():
            raise ValueError('Expected finite Nx2 UV coordinates')
        png_bytes=bytes(texture_png)
        if not png_bytes.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Expected PNG texture payload')
        uv_bytes=uv_arr.tobytes()
        uv_bv=len(doc['bufferViews'])
        uv_acc=len(doc['accessors'])
        doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':len(uv_bytes),'target':34962})
        doc['accessors'].append({'bufferView':uv_bv,'componentType':5126,'count':len(local),'type':'VEC2',
                                 'min':uv_arr.min(0).tolist(),'max':uv_arr.max(0).tolist()})
        doc['meshes'][0]['primitives'][0]['attributes']['TEXCOORD_0']=uv_acc
        extra_chunks.append(uv_bytes)
        offset+=len(uv_bytes)
        img_bv=len(doc['bufferViews'])
        doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':len(png_bytes)})
        doc['images']=[{'bufferView':img_bv,'mimeType':'image/png'}]
        doc['samplers']=[{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}]
        doc['textures']=[{'sampler':0,'source':0}]
        doc['materials'][0]['pbrMetallicRoughness']['baseColorTexture']={'index':0}
        doc['materials'][0]['pbrMetallicRoughness']['baseColorFactor']=[1.,1.,1.,1.]
        extra_chunks.append(png_bytes)
        offset+=len(png_bytes)
    bin_pad=b'\x00'*((-offset)%4)
    if bin_pad:
        extra_chunks.append(bin_pad)
        offset+=len(bin_pad)
    doc['buffers'][0]['byteLength']=offset
    data=json.dumps(doc,separators=(',',':'),allow_nan=False).encode('utf-8')
    data+=b' '*((-len(data))%4)
    total=12+8+len(data)+8+offset
    if total>=2**32: raise ValueError('GLB exceeds 32-bit container size')
    with Path(path).open('xb') as f:
        f.write(struct.pack('<4sII',b'glTF',2,total))
        f.write(struct.pack('<I4s',len(data),b'JSON'));f.write(data)
        f.write(struct.pack('<I4s',offset,b'BIN\0'))
        f.write(local.tobytes());f.write(idx.tobytes())
        for chunk in extra_chunks:
            f.write(chunk)


def _parse_glb(path):
    raw = Path(path).read_bytes()
    if len(raw) < 28:
        raise ValueError('Invalid GLB file')
    magic, version, total = struct.unpack_from('<4sII', raw, 0)
    if magic != b'glTF' or version != 2 or total != len(raw):
        raise ValueError('Unsupported GLB container')
    json_len, json_tag = struct.unpack_from('<I4s', raw, 12)
    if json_tag != b'JSON' or 20 + json_len + 8 > len(raw):
        raise ValueError('Invalid GLB JSON chunk')
    doc = json.loads(raw[20:20 + json_len].decode('utf-8'))
    bin_off = 20 + json_len
    bin_len, bin_tag = struct.unpack_from('<I4s', raw, bin_off)
    if bin_tag != b'BIN\0' or bin_off + 8 + bin_len != len(raw):
        raise ValueError('Invalid GLB BIN chunk')
    return doc, memoryview(raw)[bin_off + 8:bin_off + 8 + bin_len]


def _read_accessor(doc, bin_view, acc_idx, expected_dtype, width):
    acc = doc['accessors'][acc_idx]
    bv = doc['bufferViews'][acc['bufferView']]
    offset = int(bv.get('byteOffset', 0)) + int(acc.get('byteOffset', 0))
    count = int(acc['count'])
    arr = np.frombuffer(bin_view, dtype=expected_dtype, count=count * width, offset=offset)
    return arr.reshape(count, width).copy() if width > 1 else arr.copy()


def read_glb(path):
    """Read a ScanMerge tile GLB into world vertices, faces, origin, colors, uvs, texture_png."""
    doc, bin_view = _parse_glb(path)
    node = doc['nodes'][0]
    origin = np.asarray(node.get('translation', [0.0, 0.0, 0.0]), dtype=float)
    prim = doc['meshes'][0]['primitives'][0]
    attrs = prim['attributes']
    local = _read_accessor(doc, bin_view, attrs['POSITION'], '<f4', 3).astype(float)
    vertices = local + origin[None, :]
    idx_acc = doc['accessors'][prim['indices']]
    idx_dt = '<u4' if idx_acc['componentType'] == 5125 else '<u2'
    faces = _read_accessor(doc, bin_view, prim['indices'], idx_dt, 1).astype(np.int32).reshape(-1, 3)
    colors = _read_accessor(doc, bin_view, attrs['COLOR_0'], 'u1', 4) if 'COLOR_0' in attrs else None
    uvs = _read_accessor(doc, bin_view, attrs['TEXCOORD_0'], '<f4', 2) if 'TEXCOORD_0' in attrs else None
    texture_png = None
    if doc.get('images'):
        bv = doc['bufferViews'][doc['images'][0]['bufferView']]
        off = int(bv.get('byteOffset', 0))
        sz = int(bv['byteLength'])
        texture_png = bytes(bin_view[off:off + sz])
    return vertices, faces, origin, colors, uvs, texture_png


def glb_world_bounds(path, transform_4x4):
    """Compute world AABB [[lo], [hi]] of all vertices in a GLB under 4x4 transform."""
    doc, bin_view = _parse_glb(path)
    T = np.asarray(transform_4x4, float)
    lo = np.full(3, np.inf, dtype=float)
    hi = np.full(3, -np.inf, dtype=float)
    for mesh in doc.get('meshes', []):
        for prim in mesh.get('primitives', []):
            pos_idx = prim.get('attributes', {}).get('POSITION')
            if pos_idx is None:
                continue
            pts = _read_accessor(doc, bin_view, pos_idx, '<f4', 3).astype(float)
            if len(pts) == 0:
                continue
            world = pts @ T[:3, :3].T + T[:3, 3]
            lo = np.minimum(lo, world.min(axis=0))
            hi = np.maximum(hi, world.max(axis=0))
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValueError('GLB contains no valid vertex positions')
    return [lo.tolist(), hi.tolist()]


def export(source,output,building='',floor='',room=''):
    source=Path(source).resolve();output=Path(output).resolve()
    if source==output or source in output.parents or output.exists():
        raise ValueError('Use a new output directory outside the source tileset')
    manifest=source/'tileset.json'; data=json.loads(manifest.read_text())
    if data.get('schema_version')!=1 or data.get('state')!='complete':
        raise ValueError('Expected completed ScanMerge tileset')
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=output.parent/('.'+output.name+'-'+uuid4().hex);stage.mkdir()
    records=[];seen=set()
    try:
        for t in data['tiles']:
            ident=t['id']
            if not TILE_ID.fullmatch(ident) or ident in seen: raise ValueError('Invalid tile ID')
            seen.add(ident)
            record={'id':ident,'bounds_m':t['bounds_m'],'state':t['state']}
            if t['state']=='mesh':
                p=source/ident/'mesh.ply'
                if t['uri']!=ident+'/mesh.ply' or sha(p)!=t['sha256']:
                    raise ValueError('Source tile checksum mismatch')
                v,f=read_mesh(p)
                if len(v)!=t['vertices'] or len(f)!=t['triangles']: raise ValueError('Tile count mismatch')
                dest=stage/(ident+'.glb')
                write_glb(dest,v,f,t['bounds_m'][0])
                record.update(uri=dest.name,sha256=sha(dest),triangles=len(f),vertices=len(v))
            elif t['state']!='empty': raise ValueError('Invalid tile state')
            records.append(record)
        if not any(t['state']=='mesh' for t in records): raise ValueError('No observed surfaces to export')
        result={'schema_version':1,'format':'scanmerge-glb-catalogue','reference':data['reference'],
                'source_tileset_sha256':sha(manifest),'voxel_m':data['voxel_m'],
                'scene':{'building':building,'floor':floor,'room':room},'coordinates':'metric reference session, Y up','tiles':records}
        atomic_json(stage/'scene.json',result)
        stage.rename(output)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--building',default='');p.add_argument('--floor',default='');p.add_argument('--room',default='')
    a=p.parse_args(); print(json.dumps(export(a.source,a.output,a.building,a.floor,a.room),indent=2))

if __name__=='__main__': main()
