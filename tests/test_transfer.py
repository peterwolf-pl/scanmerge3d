import hashlib
import json
from uuid import uuid4
from fastapi.testclient import TestClient
from scanmerge3d.transfer import create_app

def fixture():
    ident=str(uuid4())
    files={"manifest.json":json.dumps({"schema_version":1,"session_id":ident,"state":"complete","frame_count":1}).encode(),
           "frame_00000000/frame.json":b"{}","frame_00000000/rgb.jpg":b"synthetic test bytes"}
    offer={"session_id":ident,"files":[{"path":n,"size":len(b),"sha256":hashlib.sha256(b).hexdigest()} for n,b in files.items()]}
    return ident,files,offer

def test_resume_integrity_publish(tmp_path):
    ident,files,offer=fixture()
    headers={"authorization":"Bearer "+"x"*32}
    with TestClient(create_app(tmp_path,"x"*32)) as c:
        assert c.post("/v1/offer",json=offer).status_code==401
        r=c.post("/v1/offer",json=offer,headers=headers)
        assert len(r.json()["missing"])==3
        base="/v1/session/"+ident
        name="frame_00000000/rgb.jpg"
        assert c.put(base+"/file/"+name,content=b"X"*len(files[name]),headers=headers).status_code==422
        assert c.put(base+"/file/"+name,content=files[name],headers=headers).status_code==200
        assert len(c.post("/v1/offer",json=offer,headers=headers).json()["missing"])==2
        assert c.post(base+"/publish",headers=headers).status_code==409
        for n,b in files.items():
            assert c.put(base+"/file/"+n,content=b,headers=headers).status_code==200
        assert c.post(base+"/publish",headers=headers).json()["published"]
        assert (tmp_path/"captures"/(ident+".scanmerge")/name).read_bytes()==files[name]
        assert c.post("/v1/offer",json=offer,headers=headers).json()["published"]

def test_path_rejected(tmp_path):
    _,_,offer=fixture()
    offer["files"][0]["path"]="../escape"
    with TestClient(create_app(tmp_path,"x"*32)) as c:
        assert c.post("/v1/offer",json=offer,headers={"authorization":"Bearer "+"x"*32}).status_code==400
