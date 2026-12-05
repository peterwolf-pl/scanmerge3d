import json
import subprocess
import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
from scanmerge3d.appearance import export as export_colored_scene
from scanmerge3d.compose_scene import compose_streaming_scene
from scanmerge3d.fusion_metal import find_metal_worker, metal_capability, usdz_to_glb
from scanmerge3d.glb_tiles import read_glb, write_glb
from scanmerge3d.studio import create_app
from scanmerge3d.tiles import run
from test_tiles import fixture


def test_compose_preserves_uv_textures_and_serves_objects_in_studio(tmp_path):
    ws = tmp_path / "ws"
    src = ws / "captures" / "A.scanmerge"
    src.parent.mkdir(parents=True)
    fixture(src)
    manifest = json.loads((src / "manifest.json").read_text())
    for folder in src.glob("frame_*"):
        img = np.zeros((64, 64, 3), np.uint8)
        img[:, :, 1] = 200
        assert cv2.imwrite(str(folder / "rgb.jpg"), img)

    tiles = ws / "tiles" / "room"
    run([src], tiles, [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92], voxel=0.02, cells=8, backend="cpu")
    room_scene = ws / "scenes" / "room-uv"
    export_colored_scene(tiles, [src], room_scene, mode="uv", atlas_size=128)

    # Create a distinct Object Capture GLB stand-in and publish via Studio API
    obj_src = ws / "results" / "0123456789abcdef0123456789abcdef" / "press.glb"
    obj_src.parent.mkdir(parents=True)
    ov = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0], [0.0, 0.08, 0.0], [0.0, 0.0, 0.08]])
    of = np.array([[0, 1, 2], [0, 2, 3]])
    write_glb(obj_src, ov, of, [0.0, 0.0, 0.0], colors=np.full((4, 4), 240, np.uint8))

    pts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.3, 0.4, 0.2], [0.6, 0.2, 0.5], [0.2, 0.7, 0.4]]
    controls = [{"id": f"c{i}", "model_xyz": p, "reference_xyz_m": p} for i, p in enumerate(pts[:4])]
    checks = [{"id": f"k{i}", "model_xyz": p, "reference_xyz_m": p} for i, p in enumerate(pts[4:])]

    with TestClient(create_app(ws)) as client:
        caps = client.get("/api/capabilities").json()
        assert "metal_tsdf" in caps

        pub = client.post("/api/assets/publish", headers={"origin": "http://127.0.0.1:8765"}, json={
            "object_id": "MKA-press-01",
            "reference_session": "A.scanmerge",
            "asset_path": "results/0123456789abcdef0123456789abcdef/press.glb",
            "controls": controls,
            "checkpoints": checks,
            "review_note": "Checked test machine placement",
        })
        assert pub.status_code == 200, pub.text
        ver = pub.json()["version"]

        comp = client.post("/api/compose", headers={"origin": "http://127.0.0.1:8765"}, json={
            "base_scene": "room-uv",
            "scene_name": "room-composed",
            "review_note": "Compose press into UV room",
            "objects": [{
                "object_id": "MKA-press-01",
                "version": ver,
                "mask": {"center_m": [0.0, 0.0, -1.0], "half_extents_m": [0.06, 0.06, 0.06], "rotation": np.eye(3).tolist()},
                "mask_review": "Center mask check",
            }],
        })
        assert comp.status_code == 200, comp.text
        body = comp.json()
        assert body["objects"] == 1
        assert body["removed_triangles_by_object"]["MKA-press-01"] > 0

        sc = client.get("/api/scenes/room-composed").json()
        assert len(sc["objects"]) == 1
        obj_uri = sc["objects"][0]["uri"]
        assert client.get(f"/api/scenes/room-composed/asset/{obj_uri}").status_code == 200
        # Verify room GLB tiles kept UV coordinates & PNG texture after masking
        textured = False
        for t in sc["tiles"]:
            _, _, _, _, uvs, png = read_glb(ws / "scenes" / "room-composed" / t["levels"][0]["uri"])
            if uvs is not None and png is not None:
                textured = True
        assert textured


def test_real_modelio_usdz_to_glb(tmp_path):
    if find_metal_worker() is None:
        pytest.skip("Native ModelIO converter binary not built")
    # Build a textured synthetic USDZ via SceneKit + Swift tool to test real ModelIO USDZ -> GLB conversion.
    usdz = tmp_path / "box.usdz"
    swift_gen = (
        "import SceneKit\nimport Foundation\n"
        "let s = SCNScene()\n"
        "let g = SCNBox(width: 0.4, height: 0.3, length: 0.2, chamferRadius: 0)\n"
        "let n = SCNNode(geometry: g)\n"
        "s.rootNode.addChildNode(n)\n"
        f"s.write(to: URL(fileURLWithPath: \"{usdz}\"), options: nil, delegate: nil, progressHandler: nil)\n"
    )
    res = subprocess.run(["swift", "-e", swift_gen], capture_output=True, text=True, timeout=30)
    if res.returncode != 0 or not usdz.is_file():
        pytest.skip(f"SceneKit USDZ fixture generation unavailable: {res.stderr}")
    glb = tmp_path / "box.glb"
    usdz_to_glb(usdz, glb)
    v, f, _, _, uvs, _ = read_glb(glb)
    assert len(v) >= 8 and len(f) >= 12
