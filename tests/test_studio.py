from fastapi.testclient import TestClient
from scanmerge3d.studio import create_app

def test_local_studio(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/scans").json() == []
        assert client.get("/",headers={"host":"evil.example"}).status_code == 403
        assert client.post("/api/jobs",json={"source":"a","target":"b"}).status_code == 403
        response = client.post("/api/jobs",headers={"origin":"http://127.0.0.1:8765"},
                               json={"source":"../a.scanmerge","target":"b.scanmerge"})
        assert response.status_code == 400
