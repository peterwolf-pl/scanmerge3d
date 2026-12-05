import hashlib
import json
from uuid import uuid4
import pytest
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

@pytest.mark.parametrize("difference", [None, "extra", "changed", "missing", "symlink"])
def test_published_reoffer_with_finder_metadata(tmp_path, difference):
    ident,files,offer=fixture()
    headers={"authorization":"Bearer "+"x"*32}
    with TestClient(create_app(tmp_path,"x"*32)) as c:
        final=tmp_path/"captures"/(ident+".scanmerge")
        for name,content in files.items():
            path=final/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(content)
        metadata=final/".DS_Store"
        metadata.write_bytes(b"synthetic Finder metadata")
        (final/"frame_00000000"/".DS_Store").write_bytes(b"nested synthetic Finder metadata")
        name="frame_00000000/rgb.jpg"
        if difference=="extra":
            (final/".unexpected").write_bytes(b"unexpected file")
        elif difference=="changed":
            (final/name).write_bytes(b"X"*len(files[name]))
        elif difference=="missing":
            (final/name).unlink()
        elif difference=="symlink":
            metadata.unlink()
            metadata.symlink_to(final/name)
        response=c.post("/v1/offer",json=offer,headers=headers)
        if difference is None:
            assert response.status_code==200
            assert response.json()=={"session_id":ident,"published":True,"missing":[]}
        else:
            assert response.status_code==409
            assert response.json()["detail"]=="Session UUID already published with different contents"

@pytest.mark.parametrize("path", ["../escape", "frame_00000000/.DS_Store"])
def test_path_rejected(tmp_path, path):
    _,_,offer=fixture()
    offer["files"][0]["path"]=path
    with TestClient(create_app(tmp_path,"x"*32)) as c:
        assert c.post("/v1/offer",json=offer,headers={"authorization":"Bearer "+"x"*32}).status_code==400

def test_health_sessions_and_auto_tls(tmp_path):
    from scanmerge3d.transfer import ensure_auto_tls, load_or_create_token
    ident,files,offer=fixture()
    token, created = load_or_create_token(tmp_path)
    assert created and len(token) >= 32
    token2, created2 = load_or_create_token(tmp_path)
    assert not created2 and token2 == token
    cert, key, ca_cer = ensure_auto_tls(tmp_path, ["test-mac.local", "localhost"], ["127.0.0.1"])
    assert cert.is_file() and key.is_file() and ca_cer.is_file()
    headers={"authorization":"Bearer "+token}
    with TestClient(create_app(tmp_path,token)) as c:
        assert c.get("/v1/health").json()["ok"] is True
        assert c.get("/v1/sessions").status_code == 401
        assert c.get("/v1/sessions", headers=headers).json() == {"sessions": []}
        assert len(c.post("/v1/offer",json=offer,headers=headers).json()["missing"])==3
        for n,b in files.items():
            assert c.put(f"/v1/session/{ident}/file/{n}",content=b,headers=headers).status_code==200
        assert c.post(f"/v1/session/{ident}/publish",headers=headers).json()["published"]
        assert c.get("/v1/sessions", headers=headers).json() == {"sessions": [ident]}


def test_room_geometry_pull_and_annotations_roundtrip(tmp_path):
    from scanmerge3d.studio import create_app as create_studio
    plans = tmp_path / "plans"
    plans.mkdir()
    plan_data = {
        "schema_version": 1,
        "units": "m",
        "walls": [{"id": "w1", "start": [0.0, 0.0], "end": [3.0, 0.0], "thickness": 0.14, "height": 2.6}],
        "doors": [], "windows": [], "openings": [],
        "objects": [{"id": "o1", "category": "table", "center": [1.5, 1.0], "size": [1.2, 0.75, 0.8], "yaw_rad": 0.0}],
        "bounds": [0.0, 0.0, 3.0, 2.0],
        "metrics": {"wall_count": 1, "object_count": 1},
    }
    raw_bytes = json.dumps(plan_data).encode()
    (plans / "demo.plan.json").write_bytes(raw_bytes)
    headers = {"authorization": "Bearer " + "t" * 32}

    with TestClient(create_app(tmp_path, "t" * 32)) as tc:
        assert tc.get("/v1/room-geometries").status_code == 401
        listed = tc.get("/v1/room-geometries", headers=headers).json()
        assert listed["geometries"] == [{
            "name": "demo.plan.json", "stem": "demo", "kind": "plan",
            "wall_count": 1, "object_count": 1, "annotation_count": 0,
        }]
        geom = tc.get("/v1/room-geometry/demo.plan.json", headers=headers).json()
        assert len(geom["walls"]) == 1 and len(geom["objects"]) == 1 and geom["annotations"] == []
        assert tc.get("/v1/room-geometry/../secret", headers=headers).status_code in (400, 404)

        posted = tc.post("/v1/room-geometry/demo.plan.json/annotations", headers=headers, json={
            "position_m": [1.2, 1.1, 0.05],
            "target_kind": "wall",
            "target_id": "w1",
            "note": "Wall shifted ~15 cm",
        })
        assert posted.status_code == 200
        ann_id = posted.json()["annotation"]["id"]
        assert posted.json()["count"] == 1
        assert (plans / "demo.plan.json").read_bytes() == raw_bytes
        assert len(tc.get("/v1/room-geometry/demo.plan.json", headers=headers).json()["annotations"]) == 1

    with TestClient(create_studio(tmp_path)) as sc:
        fps = sc.get("/api/floorplans").json()["generated"]
        assert fps[0]["annotation_count"] == 1
        assert len(sc.get("/api/floorplans/demo/plan").json()["annotations"]) == 1
        dl = sc.delete(f"/api/floorplans/demo/annotations/{ann_id}", headers={"origin": "http://127.0.0.1:8765"})
        assert dl.status_code == 200 and dl.json()["remaining"] == 0
