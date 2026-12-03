from fastapi.testclient import TestClient
from scanmerge3d.studio import create_app

def test_photo_folder_listing_and_missing_worker(tmp_path):
    app=create_app(tmp_path)
    (tmp_path/"photos"/"Press-001").mkdir()
    with TestClient(app) as c:
        assert c.get("/api/photos").json()=={"worker_configured":False,"folders":["Press-001"]}
        r=c.post("/api/photos/reconstruct",headers={"origin":"http://127.0.0.1:8765"},
                 json={"folder":"Press-001","detail":"full"})
        assert r.status_code==503

def test_invalid_photo_folder_and_detail(tmp_path):
    worker=tmp_path/"worker";worker.write_text("test fixture only")
    app=create_app(tmp_path,worker)
    with TestClient(app) as c:
        for folder,detail in [("..","full"),("missing","full"),("test","fake")]:
            r=c.post("/api/photos/reconstruct",headers={"origin":"http://127.0.0.1:8765"},
                     json={"folder":folder,"detail":detail})
            assert r.status_code==400
