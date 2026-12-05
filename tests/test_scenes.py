import json
from fastapi.testclient import TestClient
from scanmerge3d.studio import create_app

def test_scene_assets_allowlist(tmp_path):
    p=tmp_path/"scenes"/"room";p.mkdir(parents=True)
    name="tile-0-0-0-lod0.glb"
    (p/name).write_bytes(b"fixture")
    (p/"unlisted.glb").write_bytes(b"private")
    (p/"scene.json").write_text(json.dumps({"schema_version":1,"format":"scanmerge-streaming-catalogue","scene":{"room":"Test"},"tiles":[{"levels":[{"uri":name,"bytes":7}]}]}))
    with TestClient(create_app(tmp_path)) as c:
        assert c.get("/api/scenes").json()[0]["name"]=="room"
        assert c.get("/api/scenes/room/asset/"+name).content==b"fixture"
        assert c.get("/api/scenes/room/asset/unlisted.glb").status_code==404
        (p/name).write_bytes(b"changed length")
        assert c.get("/api/scenes/room/asset/"+name).status_code==409
