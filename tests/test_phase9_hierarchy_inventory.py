import json
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from scanmerge3d.appearance import export as export_colored_scene
from scanmerge3d.glb_tiles import write_glb
from scanmerge3d.inventory_baza import InventoryAdapterConfig, ReadOnlyInventoryAdapter
from scanmerge3d.museum_hierarchy import (
    COEXISTENCE_MODES,
    RECONSTRUCTION_LAYERS,
    MuseumHierarchyStore,
    compose_hybrid_room_scene,
)
from scanmerge3d.studio import create_app
from scanmerge3d.tiles import run
from test_tiles import fixture


def test_museum_hierarchy_streaming_visibility_and_se3_validation(tmp_path):
    store = MuseumHierarchyStore(tmp_path)
    idx0 = store.get_index()
    assert idx0["uuid"]

    b = store.add_building("Printing House", metric_reference="TotalStation-MKA-Y-up")
    f0 = store.add_floor(b["uuid"], "Ground Floor", elevation_m=0.0)
    f1 = store.add_floor(b["uuid"], "First Floor", elevation_m=3.6, local_origin_m=[0.0, 3.6, 0.0])

    # Non-metric / scaled transform must be rejected cleanly
    bad_mat = np.eye(4)
    bad_mat[:3, :3] *= 1.1
    with pytest.raises(ValueError):
        store.add_room(b["uuid"], f0["uuid"], "Bad Room", T_floor_room=bad_mat.tolist())

    T_r1 = np.eye(4)
    T_r1[:3, 3] = [4.0, 0.0, 2.0]
    r1 = store.add_room(b["uuid"], f0["uuid"], "Press Hall", T_floor_room=T_r1.tolist(), bounds_m=[[0, -1, 0], [8, 4, 6]])
    r2 = store.add_room(b["uuid"], f1["uuid"], "Binding Archive", bounds_m=[[20, 3, 20], [28, 7, 26]])

    store.attach_room_content(
        r1["uuid"],
        capture_sessions=[{"session_name": "press_01.scanmerge", "manifest_sha256": "abc"}],
        reference_markers=[{"tag_id": 10, "measured_size_m": 0.16, "role": "control"}],
        room_geometry_version={"scene_name": "press_uv", "lods": [{"level": 0}, {"level": 1}]},
        architectural_element_version={"source_type": "roomplan", "plan_stem": "ground"},
    )
    T_obj = np.eye(4)
    T_obj[:3, 3] = [1.5, 0.0, 0.5]
    obj = store.add_or_update_object(
        r1["uuid"],
        "MKA-Letterpress-01",
        coexistence_mode="replace",
        local_origin_m=[0.0, 0.0, 0.0],
        T_room_object=T_obj.tolist(),
        object_version={
            "version": "v1",
            "asset_file": "model.usdz",
            "lods": [{"level": 0, "uri": "obj-lod0.glb"}, {"level": 1, "uri": "obj-lod1.glb"}],
            "mask": {"center_m": [1.5, 0.5, 0.5], "half_extents_m": [0.8, 0.8, 0.8], "rotation": np.eye(3).tolist()},
        },
        photogrammetry={"take_id": "take-99", "photo_count": 180},
        textures={"atlas_size": 2048, "tag_mask_mode": "strict_clean"},
        detail_version={
            "name": "Ink_Roller_Assembly",
            "uri": "detail-roller.glb",
            "lods": [{"level": 0, "uri": "detail-lod0.glb"}],
        },
        inventory_metadata={"inventory_id": "MKAL-42", "name": "Cylinder Press", "read_only": True},
    )
    # Add second hidden object on Room 2 to test lazy room skipping
    store.add_or_update_object(r2["uuid"], "MKA-Bindery-02", coexistence_mode="coexist")

    # Delete r2's room file or spy on reads to prove streaming ONLY room 1 never loads room 2 into RAM!
    r2_file = store.rooms_dir / f"{r2['uuid']}.json"
    r2_raw = r2_file.read_text()
    r2_file.unlink()
    try:
        streamed = store.stream_selective(room_uuid=r1["uuid"])
        assert streamed["rooms_loaded"] == 1
        assert streamed["rooms_skipped"] >= 1
        rm = streamed["rooms"][0]
        assert rm["uuid"] == r1["uuid"]
        # T_building_object == T_floor_room(4,0,2) @ T_room_object(1.5,0,0.5) => (5.5,0,2.5)
        pos = np.asarray(rm["objects"][0]["T_building_object"])[:3, 3]
        assert np.allclose(pos, [5.5, 0.0, 2.5], atol=1e-6)
        assert len(rm["room_geometry_masks"]) == 1
        assert rm["objects"][0]["details"][0]["name"] == "Ink_Roller_Assembly"
    finally:
        r2_file.write_text(r2_raw)

    # Visibility toggles isolate floor/room/object cleanly
    store.set_visibility(visible=False, building_uuid=b["uuid"], floor_uuid=f1["uuid"])
    s_vis = store.stream_selective(visible_only=True)
    assert s_vis["rooms_loaded"] == 1
    assert s_vis["rooms"][0]["uuid"] == r1["uuid"]

    store.set_visibility(visible=False, room_uuid=r1["uuid"], object_uuid=obj["uuid"])
    s_obj_hidden = store.stream_selective(room_uuid=r1["uuid"], visible_only=True)
    assert s_obj_hidden["rooms"][0]["objects"] == []


def test_hybrid_reconstruction_coexist_vs_replace_preserves_originals(tmp_path):
    ws = tmp_path / "ws"
    src = ws / "captures" / "A.scanmerge"
    src.parent.mkdir(parents=True)
    fixture(src)
    for folder in src.glob("frame_*"):
        img = np.full((64, 64, 3), 180, dtype=np.uint8)
        cv2.imwrite(str(folder / "rgb.jpg"), img)

    tiles = ws / "tiles" / "room"
    run([src], tiles, [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92], voxel=0.02, cells=8, backend="cpu")
    room_scene = ws / "scenes" / "room-base"
    export_colored_scene(tiles, [src], room_scene, mode="uv", atlas_size=128)
    base_scene_before = (room_scene / "scene.json").read_bytes()

    obj_src = ws / "results" / "0123456789abcdef0123456789abcdef" / "machine.glb"
    obj_src.parent.mkdir(parents=True)
    ov = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0], [0.0, 0.08, 0.0], [0.0, 0.0, 0.08]])
    of = np.array([[0, 1, 2], [0, 2, 3]])
    write_glb(obj_src, ov, of, [0.0, 0.0, 0.0], colors=np.full((4, 4), 240, np.uint8))

    pts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.3, 0.4, 0.2], [0.6, 0.2, 0.5], [0.2, 0.7, 0.4]]
    controls = [{"id": f"c{i}", "model_xyz": p, "reference_xyz_m": p} for i, p in enumerate(pts[:4])]
    checks = [{"id": f"k{i}", "model_xyz": p, "reference_xyz_m": p} for i, p in enumerate(pts[4:])]

    with TestClient(create_app(ws)) as client:
        headers = {"Origin": "http://127.0.0.1:8765"}
        pub = client.post("/api/assets/publish", headers=headers, json={
            "object_id": "MKA-press-hybrid",
            "reference_session": "A.scanmerge",
            "asset_path": "results/0123456789abcdef0123456789abcdef/machine.glb",
            "controls": controls,
            "checkpoints": checks,
            "review_note": "Verified hybrid placement",
        })
        assert pub.status_code == 200
        ver = pub.json()["version"]

        # Coexist mode: room triangles are NOT deleted (0 removed), machine and room coexist
        r_co = client.post("/api/compose/hybrid", headers=headers, json={
            "base_scene": "room-base",
            "scene_name": "room-coexist",
            "review_note": "Keep both low-res room and hi-res press",
            "coexistence_mode": "coexist",
            "objects": [{
                "object_id": "MKA-press-hybrid",
                "version": ver,
                "mask": {"center_m": [0.0, 0.0, -1.0], "half_extents_m": [0.06, 0.06, 0.06], "rotation": np.eye(3).tolist()},
                "mask_review": "Box ignored in coexist mode",
            }],
            "building_context": {"roomplan_stem": "ground"},
            "mechanical_details": [{"id": "gear-01"}],
        })
        assert r_co.status_code == 200
        sc_co = json.loads((ws / "scenes" / "room-coexist" / "scene.json").read_text())
        assert sc_co["coexistence_mode"] == "coexist"
        assert sum(sc_co["removed_triangles_by_object"].values()) == 0
        assert set(sc_co["hybrid_layers"].keys()) == set(RECONSTRUCTION_LAYERS)

        # Replace mode: masks overlapping room triangles while base_scene remains untouched on disk
        r_rep = client.post("/api/compose/hybrid", headers=headers, json={
            "base_scene": "room-base",
            "scene_name": "room-replace",
            "review_note": "Replace press volume with hi-res Object Capture",
            "coexistence_mode": "replace",
            "objects": [{
                "object_id": "MKA-press-hybrid",
                "version": ver,
                "mask": {"center_m": [0.0, 0.0, -1.0], "half_extents_m": [0.5, 0.5, 0.5], "rotation": np.eye(3).tolist()},
                "mask_review": "Reviewed mask inside room",
            }],
        })
        assert r_rep.status_code == 200
        assert (room_scene / "scene.json").read_bytes() == base_scene_before


def test_readonly_baza_mkal_adapter_disabled_and_snapshot(tmp_path):
    adapter = ReadOnlyInventoryAdapter(store_path=tmp_path / "inv.json")
    assert adapter.get_status()["enabled"] is False
    assert adapter.get_status()["mode"] == "disabled"
    with pytest.raises(PermissionError, match="disabled by default"):
        adapter.lookup("MKA-100")

    # Never assumes undocumented baza.mkal.pl endpoints
    with pytest.raises(ValueError, match="http_url_template"):
        adapter.configure({"enabled": True, "mode": "http_configured"})
    with pytest.raises(ValueError, match="HTTPS"):
        adapter.configure({"enabled": True, "mode": "http_configured", "http_url_template": "http://baza.mkal.pl/{inventory_id}"})

    snap = tmp_path / "baza_snapshot.json"
    snap.write_text(json.dumps({
        "items": [{
            "inventory_id": "MKAL-1895-01",
            "name": "Krause Guillotine Cutter",
            "description": "Cast-iron nineteenth-century paper cutter.",
            "author_or_manufacturer": "Karl Krause, Leipzig",
            "historical_metadata": {"year": 1895, "collection": "Printing Machinery"},
            "photographs": ["img_01.jpg"],
            "model_versions": ["v1"],
            "physical_location": {"building": "Main", "floor": "Ground", "room": "Press Hall"},
        }]
    }))
    adapter.configure({"enabled": True, "mode": "local_snapshot", "snapshot_path": str(snap)})
    rec = adapter.lookup("MKAL-1895-01")
    assert rec["read_only"] is True
    assert rec["author_or_manufacturer"] == "Karl Krause, Leipzig"
    assert rec["historical_metadata"]["year"] == 1895
    assert rec["physical_location"]["room"] == "Press Hall"


def test_phase9_hierarchy_and_inventory_studio_api(tmp_path):
    snap = tmp_path / "snapshot.json"
    snap.write_text(json.dumps([{"inventory_id": "INV-9", "name": "Hand Press"}]))

    client = TestClient(create_app(tmp_path / "ws"))
    headers = {"Origin": "http://127.0.0.1:8765"}

    assert client.get("/api/inventory/config").json()["enabled"] is False
    assert client.get("/api/inventory/lookup/INV-9").status_code == 403

    r_cfg = client.post(
        "/api/inventory/config",
        headers=headers,
        json={"enabled": True, "mode": "local_snapshot", "snapshot_path": str(snap)},
    )
    assert r_cfg.status_code == 200

    b = client.post("/api/hierarchy/building", headers=headers, json={"name": "MKA Main"}).json()
    fl = client.post("/api/hierarchy/floor", headers=headers, json={"building_uuid": b["uuid"], "name": "Ground"}).json()
    rm = client.post("/api/hierarchy/room", headers=headers, json={"building_uuid": b["uuid"], "floor_uuid": fl["uuid"], "name": "Workshop"}).json()
    obj = client.post(
        "/api/hierarchy/object",
        headers=headers,
        json={"room_uuid": rm["uuid"], "object_id": "Press-A", "coexistence_mode": "coexist", "inventory_id": "INV-9"},
    ).json()
    assert obj["inventory_metadata"]["name"] == "Hand Press"
    assert obj["inventory_metadata"]["read_only"] is True

    stream = client.post("/api/hierarchy/stream", headers=headers, json={"room_uuid": rm["uuid"]}).json()
    assert stream["rooms_loaded"] == 1
    assert stream["rooms"][0]["objects"][0]["object_id"] == "Press-A"
