import json
import math
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient

from scanmerge3d.cad import read_plan
from scanmerge3d.floorplan import (
    align_rooms_by_door,
    build_wall_mesh_3d,
    dominant_angle,
    export_dxf,
    export_glb,
    export_obj,
    export_openplan3d_json,
    export_pdf,
    export_ply,
    export_svg,
    export_wall_scene,
    extract_walls_from_points,
    parse_roomplan,
    remove_statistical_outliers,
    straighten_furniture,
    straighten_plan,
    suggest_door_pair,
    texture_wall_scene,
    voxel_downsample,
)
from scanmerge3d.glb_tiles import read_glb, write_glb
from scanmerge3d.studio import create_app as create_studio_app
from scanmerge3d.transfer import create_app as create_transfer_app
from test_tiles import fixture as make_capture_fixture


def _rp_transform(cx: float, cy: float, cz: float, angle_rad: float) -> list[float]:
    ux, uz = math.cos(angle_rad), math.sin(angle_rad)
    return [
        ux, 0.0, uz, 0.0,
        0.0, 1.0, 0.0, 0.0,
        -uz, 0.0, ux, 0.0,
        cx, cy, cz, 1.0,
    ]


def _synthetic_roomplan(angle_deg: float = 25.0, id_prefix: str = "r1") -> dict:
    theta = math.radians(angle_deg)
    ca, sa = math.cos(theta), math.sin(theta)

    def rot(x: float, z: float) -> tuple[float, float]:
        return x * ca - z * sa, x * sa + z * ca

    # 4m x 3m room centered at (2, 1.5) before rotation
    walls_local = [
        (f"{id_prefix}_w_south", 2.0, 0.0, 4.0, 0.0),
        (f"{id_prefix}_w_east", 4.0, 1.5, 3.0, math.pi / 2),
        (f"{id_prefix}_w_north", 2.0, 3.0, 4.0, math.pi),
        (f"{id_prefix}_w_west", 0.0, 1.5, 3.0, -math.pi / 2),
    ]
    walls = []
    for wid, lx, lz, length, l_ang in walls_local:
        wx, wz = rot(lx, lz)
        walls.append(
            {
                "identifier": wid,
                "category": {"wall": {}},
                "dimensions": [length, 2.7, 0.16],
                "transform": _rp_transform(wx, 1.35, wz, theta + l_ang),
            }
        )
    dx, dz = rot(4.0, 1.5)
    doors = [
        {
            "identifier": f"{id_prefix}_door",
            "parentIdentifier": f"{id_prefix}_w_east",
            "category": {"door": {"isOpen": False}},
            "dimensions": [0.9, 2.1, 0.16],
            "transform": _rp_transform(dx, 1.05, dz, theta + math.pi / 2),
        }
    ]
    wx, wz = rot(2.0, 0.0)
    windows = [
        {
            "identifier": f"{id_prefix}_win",
            "parentIdentifier": f"{id_prefix}_w_south",
            "category": {"window": {}},
            "dimensions": [1.2, 1.3, 0.16],
            "transform": _rp_transform(wx, 1.55, wz, theta),
        }
    ]
    fx, fz = rot(2.0, 1.5)
    floors = [
        {
            "identifier": f"{id_prefix}_floor",
            "dimensions": [4.0, 3.0, 0.0],
            "transform": _rp_transform(fx, 0.0, fz, theta),
        }
    ]
    return {
        "walls": walls,
        "doors": doors,
        "windows": windows,
        "openings": [],
        "floors": floors,
        "sections": [{"center": [fx, 0.0, fz], "label": "livingRoom"}],
    }


def test_pointcloud_cleanup_and_wall_extraction(tmp_path):
    rng = np.random.default_rng(7)
    # Build a synthetic rotated 4m x 3m room in ARKit Y-up coordinates
    pts = []
    # Floor at y = -0.10
    fx = rng.uniform(0.0, 4.0, 600)
    fz = rng.uniform(0.0, 3.0, 600)
    pts.append(np.column_stack((fx, np.full(600, -0.10) + rng.normal(0, 0.005, 600), fz)))
    # 4 vertical walls (y from 0.0 to 2.4)
    for axis, val, span in [("z", 0.0, 4.0), ("z", 3.0, 4.0), ("x", 0.0, 3.0), ("x", 4.0, 3.0)]:
        u = rng.uniform(0.0, span, 450)
        y = rng.uniform(0.0, 2.4, 450)
        noise = rng.normal(0, 0.006, 450)
        if axis == "z":
            pts.append(np.column_stack((u, y, np.full(450, val) + noise)))
        else:
            pts.append(np.column_stack((np.full(450, val) + noise, y, u)))
    # Add isolated outliers far from room
    pts.append(np.array([[15.0, 1.0, 15.0], [-12.0, 1.5, -9.0]]))
    cloud = np.vstack(pts)

    # Rotate room around Y by 22 deg
    ang = math.radians(22.0)
    ca, sa = math.cos(ang), math.sin(ang)
    rot_cloud = cloud.copy()
    rot_cloud[:, 0] = cloud[:, 0] * ca - cloud[:, 2] * sa
    rot_cloud[:, 2] = cloud[:, 0] * sa + cloud[:, 2] * ca

    cleaned = remove_statistical_outliers(voxel_downsample(rot_cloud, 0.03), k=8, std_ratio=2.0)
    assert len(cleaned) < len(rot_cloud)
    assert np.max(np.abs(cleaned[:, 0])) < 6.0

    raw_plan = extract_walls_from_points(rot_cloud, voxel_size=0.03)
    assert len(raw_plan["walls"]) == 4

    straight = straighten_plan(raw_plan, align_dominant=True, ortho_snap_deg=8.0, endpoint_snap_m=0.12)
    assert straight["metadata"]["straightened"] is True
    assert straight["metrics"]["wall_count"] == 4
    # All walls should now be strictly horizontal or vertical
    for w in straight["walls"]:
        dx = abs(w["end"][0] - w["start"][0])
        dy = abs(w["end"][1] - w["start"][1])
        assert min(dx, dy) < 1e-4
    # Area should match 4m x 3m = 12 m^2 closely
    assert 11.0 <= straight["metrics"]["floor_area_m2"] <= 13.0

    # Verify DXF, SVG, PDF, OpenPlan3D exports
    dxf_path = export_dxf(straight, tmp_path / "room.dxf")
    svg_path = export_svg(straight, tmp_path / "room.svg")
    pdf_path = export_pdf(straight, tmp_path / "room.pdf")
    assert dxf_path.stat().st_size > 100
    assert "<svg" in svg_path.read_text(encoding="utf-8")
    assert pdf_path.read_bytes().startswith(b"%PDF")
    cad_loaded = read_plan(dxf_path)
    assert cad_loaded["units"] == "m"
    assert len(cad_loaded["polylines"]) >= 4


def test_roomplan_straighten_collinear_and_door_stitch():
    rp1 = _synthetic_roomplan(angle_deg=27.0, id_prefix="r1")
    rp2 = _synthetic_roomplan(angle_deg=-15.0, id_prefix="r2")
    p1 = straighten_plan(parse_roomplan(rp1))
    p2 = straighten_plan(parse_roomplan(rp2))

    assert abs(dominant_angle(p1["walls"])) < 1e-4
    assert len(p1["wall_pieces"]) > len(p1["walls"])  # door & window cut wall segments
    assert math.isclose(p1["metrics"]["floor_area_m2"], 12.0, abs_tol=0.25)

    pair = suggest_door_pair(p1, p2)
    assert pair == ("r1_door", "r2_door")

    stitched = align_rooms_by_door(p1, p2, pair[0], pair[1])
    assert stitched["metrics"]["wall_count"] == 8
    assert stitched["metrics"]["door_count"] == 2
    assert stitched["metrics"]["floor_area_m2"] > 20.0

    handoff = export_openplan3d_json(stitched)
    assert handoff["openplanHandoffVersion"] == 1
    assert len(handoff["walls"]) == 8
    assert len(handoff["doors"]) == 2


def test_transfer_and_studio_floorplan_endpoints(tmp_path):
    rp1 = _synthetic_roomplan(angle_deg=18.0, id_prefix="a")
    rp2 = _synthetic_roomplan(angle_deg=-12.0, id_prefix="b")
    token = "t" * 32
    headers = {"authorization": "Bearer " + token}

    with TestClient(create_transfer_app(tmp_path, token)) as tc:
        # Simulate workspace plans directory being cleaned while transfer server is running
        (tmp_path / "plans").rmdir()
        id1, id2 = str(uuid4()), str(uuid4())
        r1 = tc.post("/v1/roomplan", json={"session_id": id1, "label": "Room A", "roomplan": rp1}, headers=headers)
        r2 = tc.post("/v1/roomplan", json={"session_id": id2, "label": "Room B", "roomplan": rp2}, headers=headers)
        assert r1.status_code == 200 and r1.json()["published"] is True
        assert r2.status_code == 200 and r2.json()["published"] is True
        f1, f2 = r1.json()["file"], r2.json()["file"]
        assert set(tc.get("/v1/roomplans", headers=headers).json()["roomplans"]) == {f1, f2}

    origin = {"Origin": "http://127.0.0.1:8765"}
    with TestClient(create_studio_app(tmp_path)) as sc:
        cat = sc.get("/api/floorplans")
        assert cat.status_code == 200
        assert f1 in cat.json()["roomplans"]

        gen = sc.post(
            "/api/floorplans/generate",
            json={"source_kind": "roomplan", "source_name": f1, "output_name": "room-a", "straighten": True},
            headers=origin,
        )
        assert gen.status_code == 200
        assert gen.json()["stem"] == "room-a"
        assert gen.json()["plan"]["metrics"]["wall_count"] == 4

        stitched = sc.post(
            "/api/floorplans/stitch",
            json={"target_plan": f1, "moving_plan": f2, "output_name": "merged-ab", "straighten": True},
            headers=origin,
        )
        assert stitched.status_code == 200
        assert stitched.json()["plan"]["metrics"]["wall_count"] == 8

        for kind, prefix in [("dxf", b"0\nSECTION"), ("svg", b"<svg"), ("pdf", b"%PDF"), ("openplan3d", b"{")]:
            dl = sc.get(f"/api/floorplans/merged-ab/file/{kind}")
            assert dl.status_code == 200
            assert dl.content.lstrip().startswith(prefix)
        for kind, prefix in [("glb", b"glTF"), ("ply", b"ply\n"), ("obj", b"# ScanMerge3D")]:
            dl = sc.get(f"/api/floorplans/merged-ab/file/{kind}")
            assert dl.status_code == 200
            assert dl.content.startswith(prefix)


def test_wall_3d_mesh_exports_and_straightened_final_composition(tmp_path):
    ws = tmp_path / "ws"
    cap = ws / "captures" / "A.scanmerge"
    cap.parent.mkdir(parents=True)
    make_capture_fixture(cap)

    rp = _synthetic_roomplan(angle_deg=30.0, id_prefix="w3d")
    raw = parse_roomplan(rp)
    straight = straighten_plan(raw)

    verts, faces, colors = build_wall_mesh_3d(straight)
    assert len(verts) > 24 and len(faces) > 12 and len(colors) == len(verts)
    assert np.isfinite(verts).all()
    assert np.allclose(straight["metadata"]["T_scene_reference"][1], [0.0, 1.0, 0.0, 0.0])

    glb_p = export_glb(straight, tmp_path / "walls.glb")
    ply_p = export_ply(straight, tmp_path / "walls.ply")
    obj_p = export_obj(straight, tmp_path / "walls.obj")
    gv, gf, origin, gcols, _, _ = read_glb(glb_p)
    assert len(gv) == len(verts) and len(gf) == len(faces) and gcols is not None
    assert origin.shape == (3,)
    assert ply_p.read_bytes().startswith(b"ply\n")
    assert "v " in obj_p.read_text(encoding="utf-8")

    # Save RoomPlan into workspace and publish straightened 3D walls linked to A.scanmerge
    plans_dir = ws / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    (plans_dir / "hall.roomplan.json").write_text(json.dumps(rp), encoding="utf-8")

    # Publish a machine GLB asset referencing A.scanmerge
    mach_glb = ws / "results" / "0123456789abcdef0123456789abcdef" / "machine.glb"
    mach_glb.parent.mkdir(parents=True)
    mv = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]])
    mf = np.array([[0, 1, 2], [0, 2, 3]])
    write_glb(mach_glb, mv, mf, [0.0, 0.0, 0.0], colors=np.full((4, 4), 220, np.uint8))

    pts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.3, 0.4, 0.2], [0.6, 0.2, 0.5], [0.2, 0.7, 0.4]]
    controls = [{"id": f"c{i}", "model_xyz": p, "reference_xyz_m": p} for i, p in enumerate(pts[:4])]
    checks = [{"id": f"k{i}", "model_xyz": p, "reference_xyz_m": p} for i, p in enumerate(pts[4:])]

    origin_hdr = {"origin": "http://127.0.0.1:8765"}
    with TestClient(create_studio_app(ws)) as client:
        gen = client.post(
            "/api/floorplans/generate",
            headers=origin_hdr,
            json={
                "source_kind": "roomplan",
                "source_name": "hall.roomplan.json",
                "output_name": "hall-straight",
                "straighten": True,
                "save_scene": True,
                "reference_session": "A.scanmerge",
            },
        )
        assert gen.status_code == 200, gen.text
        scene_name = gen.json()["scene_name"]
        assert scene_name == "hall-straight-walls"

        scenes = client.get("/api/scenes").json()
        assert any(s["name"] == scene_name for s in scenes)
        manifest = client.get(f"/api/scenes/{scene_name}").json()
        assert manifest["reference"] == "A.scanmerge"
        assert "T_scene_reference" in manifest

        pub = client.post(
            "/api/assets/publish",
            headers=origin_hdr,
            json={
                "object_id": "MKA-lathe-01",
                "reference_session": "A.scanmerge",
                "asset_path": "results/0123456789abcdef0123456789abcdef/machine.glb",
                "controls": controls,
                "checkpoints": checks,
                "review_note": "Machine aligned to hall",
            },
        )
        assert pub.status_code == 200, pub.text
        ver = pub.json()["version"]

        comp = client.post(
            "/api/compose",
            headers=origin_hdr,
            json={
                "base_scene": scene_name,
                "scene_name": "hall-final-composed",
                "review_note": "Compose machine inside straightened 3D walls",
                "objects": [{"object_id": "MKA-lathe-01", "version": ver}],
            },
        )
        assert comp.status_code == 200, comp.text
        final_scene = client.get("/api/scenes/hall-final-composed").json()
        assert len(final_scene["objects"]) == 1
        # Machine transform should now include the -30 deg Y straightening rotation from T_scene_reference
        placed_t = np.asarray(final_scene["objects"][0]["T_reference_model"], dtype=float)
        assert np.allclose(placed_t, np.asarray(manifest["T_scene_reference"], dtype=float), atol=1e-6)
        assert client.get(f"/api/scenes/hall-final-composed/asset/{final_scene['objects'][0]['uri']}").status_code == 200


def test_pointcloud_furniture_detection_and_studio_straightening(tmp_path):
    rng = np.random.default_rng(19)
    pts = []
    # Floor at y = 0.0
    pts.append(np.column_stack((rng.uniform(0.0, 5.0, 700), rng.normal(0.0, 0.005, 700), rng.uniform(0.0, 4.0, 700))))
    # 4 walls
    for axis, val, span in [("z", 0.0, 5.0), ("z", 4.0, 5.0), ("x", 0.0, 4.0), ("x", 5.0, 4.0)]:
        u = rng.uniform(0.0, span, 800)
        y = rng.uniform(0.0, 2.5, 800)
        n = rng.normal(0.0, 0.005, 800)
        if axis == "z":
            pts.append(np.column_stack((u, y, np.full(800, val) + n)))
        else:
            pts.append(np.column_stack((np.full(800, val) + n, y, u)))
    # Interior table (centered around x=2.5, z=2.0, skewed 9 deg, height 0.78m)
    ang = math.radians(9.0)
    ca, sa = math.cos(ang), math.sin(ang)
    lx = rng.uniform(-0.7, 0.7, 250)
    lz = rng.uniform(-0.4, 0.4, 250)
    ly = rng.uniform(0.15, 0.78, 250)
    pts.append(np.column_stack((2.5 + lx * ca - lz * sa, ly, 2.0 + lx * sa + lz * ca)))
    # Interior cabinet near south wall (z=0.35, depth 0.50 -> back near z=0.10, skewed -6 deg)
    pts.append(np.column_stack((rng.uniform(0.8, 2.0, 250), rng.uniform(0.15, 1.5, 250), rng.uniform(0.16, 0.66, 250))))

    plan = extract_walls_from_points(np.vstack(pts), voxel_size=0.03, detect_objects=True)
    assert plan["metrics"]["wall_count"] == 4
    assert plan["metrics"]["object_count"] >= 2

    # Straighten walls + furniture (including wall flush snap)
    straight = straighten_plan(plan, ortho_snap_deg=8.0, object_snap_deg=15.0, object_wall_snap_m=0.15)
    assert straight["metadata"]["straightened_objects"] >= 1
    for obj in straight["objects"]:
        deg = abs(math.degrees(obj["yaw_rad"])) % 90.0
        assert min(deg, 90.0 - deg) < 1e-4

    # Check DXF FURNITURE layer and 3D mesh with objects vs without objects
    dxf_p = export_dxf(straight, tmp_path / "furn.dxf")
    assert "FURNITURE" in dxf_p.read_text(encoding="utf-8", errors="ignore")
    v_with, _, _ = build_wall_mesh_3d(straight, include_objects=True)
    v_only, _, _ = build_wall_mesh_3d(straight, include_objects=False)
    assert len(v_with) > len(v_only)

    # Also test Studio endpoint POST /api/floorplans/{stem}/straighten-objects on skewed RoomPlan object
    rp = _synthetic_roomplan(angle_deg=0.0, id_prefix="f1")
    rp["objects"] = [
        {
            "identifier": "sofa_1",
            "category": {"sofa": {}},
            "dimensions": [2.0, 0.85, 0.90],
            "transform": _rp_transform(2.0, 0.425, 0.56, math.radians(10.0)),
        }
    ]
    ws = tmp_path / "ws"
    (ws / "plans").mkdir(parents=True)
    (ws / "plans" / "living.roomplan.json").write_text(json.dumps(rp), encoding="utf-8")
    origin_hdr = {"origin": "http://127.0.0.1:8765"}
    with TestClient(create_studio_app(ws)) as client:
        gen = client.post(
            "/api/floorplans/generate",
            headers=origin_hdr,
            json={
                "source_kind": "roomplan",
                "source_name": "living.roomplan.json",
                "output_name": "living",
                "straighten": True,
                "straighten_objects": False,
            },
        )
        assert gen.status_code == 200
        assert abs(math.degrees(gen.json()["plan"]["objects"][0]["yaw_rad"]) - 10.0) < 0.2

        fixed = client.post(
            "/api/floorplans/living/straighten-objects",
            headers=origin_hdr,
            json={"object_snap_deg": 15.0, "object_wall_snap_m": 0.12, "include_objects_3d": True},
        )
        assert fixed.status_code == 200, fixed.text
        body = fixed.json()
        assert body["plan"]["metadata"]["straightened_objects"] == 1
        assert abs(math.degrees(body["plan"]["objects"][0]["yaw_rad"])) < 1e-4
        # Back of sofa should snap flush against south wall inner face (wall thickness 0.16 -> inner face z=0.08, center z=0.08+0.45=0.53)
        assert math.isclose(body["plan"]["objects"][0]["center"][1], 0.53, abs_tol=0.02)
        assert client.get("/api/floorplans/living/file/openplan3d").json()["objects"][0]["identifier"] == "sofa_1"


def test_texture_3d_walls_and_furniture_from_photos(tmp_path):
    import cv2
    ws = tmp_path / "ws"
    cap = ws / "captures" / "A.scanmerge"
    cap.parent.mkdir(parents=True)
    make_capture_fixture(cap)
    # Paint distinctive textured RGB images matching the depth plane at z = -1.0 m
    for i in range(2):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:, :32] = (30, 190, 240)
        img[:, 32:] = (220, 120, 40)
        cv2.imwrite(str(cap / f"frame_{i:08d}" / "rgb.jpg"), img)

    # Plan in capture A coordinates: front wall face at z = -1.0 (centerline z = -1.07, thickness = 0.14)
    # plus a front-facing shelf/cabinet whose front face is also at z = -1.0 in view frustum.
    rp = {
        "walls": [
            {
                "identifier": "w_front",
                "category": {"wall": {}},
                "dimensions": [1.8, 1.6, 0.14],
                "transform": _rp_transform(0.0, 0.0, -1.07, 0.0),
            }
        ],
        "doors": [],
        "windows": [],
        "openings": [],
        "objects": [
            {
                "identifier": "cab_1",
                "category": {"storage": {}},
                "dimensions": [0.4, 0.6, 0.3],
                "transform": _rp_transform(0.25, -0.35, -1.15, 0.0),
            }
        ],
    }
    plan = parse_roomplan(rp)
    plan["metadata"]["capture"] = "A.scanmerge"
    plan["metadata"]["floor_y_m"] = -0.8
    plans_dir = ws / "plans"
    plans_dir.mkdir(parents=True)
    (plans_dir / "texroom.plan.json").write_text(json.dumps(plan), encoding="utf-8")

    origin_hdr = {"origin": "http://127.0.0.1:8765"}
    with TestClient(create_studio_app(ws)) as client:
        resp = client.post(
            "/api/floorplans/texroom/texture",
            headers=origin_hdr,
            json={"atlas_size": 256, "depth_tolerance_mm": 60.0, "frame_step": 1, "harmonize": False},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["scene_name"] == "texroom-walls"
        assert data["alignment"]["mode"] == "exact_plan_metadata"
        assert data["stats"]["observed_texels"] > 100

        scene_manifest = client.get("/api/scenes/texroom-walls").json()
        assert scene_manifest["appearance_mode"] == "uv"
        assert scene_manifest["tiles"][0]["colored_texels"] == data["stats"]["observed_texels"]

        glb_bytes = client.get("/api/floorplans/texroom/file/glb").content
        assert glb_bytes.startswith(b"glTF")
        _, _, _, _, uvs, png = read_glb(plans_dir / "texroom.glb")
        assert uvs is not None and len(uvs) > 0 and png is not None and png.startswith(b"\x89PNG")

        # Also test auto-alignment texturing on a rotated RoomPlan without metadata.capture
        import scanmerge3d.floorplan as fp_mod
        monkeypatch_cap = ws / "captures" / "B.scanmerge"
        monkeypatch_cap.parent.mkdir(parents=True, exist_ok=True)
        # Create a small capture matching a 4m x 3m room rotated +25 deg
        rng = np.random.default_rng(7)
        ang = math.radians(25.0)
        ca, sa = math.cos(ang), math.sin(ang)
        pts_room = [
            np.column_stack((rng.uniform(0, 4.0, 200), np.zeros(200), rng.uniform(0, 3.0, 200))),
            np.column_stack((rng.uniform(0, 4.0, 200), rng.uniform(0.2, 2.2, 200), np.zeros(200))),
            np.column_stack((rng.uniform(0, 4.0, 200), rng.uniform(0.2, 2.2, 200), np.full(200, 3.0))),
            np.column_stack((np.zeros(200), rng.uniform(0.2, 2.2, 200), rng.uniform(0, 3.0, 200))),
            np.column_stack((np.full(200, 4.0), rng.uniform(0.2, 2.2, 200), rng.uniform(0, 3.0, 200))),
        ]
        cloud = np.vstack(pts_room)
        # Transform to tilted frame
        from scanmerge3d.floorplan import align_capture_to_plan
        rot_plan = straighten_plan(parse_roomplan(_synthetic_roomplan(angle_deg=25.0, id_prefix="rot")))
        # Monkeypatch sample_session locally for synthetic geometric test
        orig_sample = __import__("scanmerge3d.geometry_merge", fromlist=["sample_session"]).sample_session
        import scanmerge3d.geometry_merge as gm
        gm.sample_session = lambda _p: np.column_stack((cloud[:, 0] * ca - cloud[:, 2] * sa + 1.2, cloud[:, 1] - 0.5, cloud[:, 0] * sa + cloud[:, 2] * ca - 0.8))
        try:
            T_est, ainfo = align_capture_to_plan(cap, rot_plan, include_objects=False)
            assert ainfo["mode"] == "4dof_wall_icp" and ainfo["overlap_0_18m"] >= 0.85
        finally:
            gm.sample_session = orig_sample
