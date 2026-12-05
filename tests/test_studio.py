import json
import time
import cv2
import numpy as np
from fastapi.testclient import TestClient
from scanmerge3d.pointcloud import VERTEX
from scanmerge3d.studio import create_app


def _make_capture(root, name="demo.scanmerge", offset=0.0, tag_ids=(10,)):
    cap = root / "captures" / name
    seg = cap / "segment_000000"
    for i in range(2):
        f = seg / f"frame_{i:08d}"
        f.mkdir(parents=True)
        cv2.imwrite(str(f / "rgb.jpg"), np.full((64, 64, 3), 180, dtype=np.uint8))
        np.ones((32, 32), dtype="<f4").tofile(f / "depth.f32le")
        np.full((32, 32), 2, dtype=np.uint8).tofile(f / "confidence.u8")
        T = np.eye(4)
        T[0, 3] = offset + 0.1 * i
        (f / "frame.json").write_text(json.dumps({
            "index": i, "timestamp_s": float(i + 1), "rgb_width": 64, "rgb_height": 64,
            "intrinsics": [[80., 0, 31.5], [0, 80., 31.5], [0, 0, 1.]],
            "T_arkit_camera": T.tolist(),
            "depth": {"file": "depth.f32le", "width": 32, "height": 32, "bytes_per_pixel": 4},
            "confidence": {"file": "confidence.u8", "width": 32, "height": 32, "bytes_per_pixel": 1},
            "quality": {"mode": "adaptive", "sharpness": 10.0, "speed_m_s": 0.05, "angular_speed_deg_s": 5.0},
        }))
        (f / "apriltags.json").write_text(json.dumps({
            "schema_version": 1, "family": "tag36h11", "image_width": 64, "image_height": 64,
            "detections": [{"id": tid, "hamming": 0, "decision_margin": 50.0, "center_px": [32, 32], "corners_px": [[20, 20], [40, 20], [40, 40], [20, 40]]} for tid in tag_ids],
        }))
    (cap / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "session_id": f"11111111-1111-1111-1111-11111111111{len(name) % 10}",
        "label": "Room 01", "lidar_enabled": True, "state": "complete", "frame_count": 2,
    }))


def test_local_studio(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/scans").json() == []
        assert client.get("/",headers={"host":"evil.example"}).status_code == 403
        assert client.post("/api/jobs",json={"source":"a","target":"b"}).status_code == 403
        response = client.post("/api/jobs",headers={"origin":"http://127.0.0.1:8765"},
                               json={"source":"../a.scanmerge","target":"b.scanmerge"})
        assert response.status_code == 400


def test_studio_capture_preview_and_reconstruct(tmp_path):
    _make_capture(tmp_path)
    with TestClient(create_app(tmp_path)) as client:
        scans = client.get("/api/scans").json()
        assert len(scans) == 1
        assert scans[0]["tags"] == [10]
        assert scans[0]["has_depth"] is True

        raw = client.get("/api/scans/demo.scanmerge/preview")
        assert raw.status_code == 200
        pts = np.frombuffer(raw.content, dtype=VERTEX)
        assert len(pts) > 0

        frames = client.get("/api/scans/demo.scanmerge/frames").json()
        assert len(frames["frames"]) == 2
        assert client.get("/api/scans/demo.scanmerge/frames/0/rgb.jpg").status_code == 200
        tags = client.get("/api/scans/demo.scanmerge/frames/0/tags").json()
        assert tags["detections"][0]["id"] == 10

        rec = client.post("/api/reconstruct", headers={"origin": "http://127.0.0.1:8765"}, json={
            "sessions": ["demo.scanmerge"], "scene_name": "demo-room",
            "voxel_mm": 20.0, "colorize": True, "bounds": [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92],
        })
        assert rec.status_code == 200
        job_id = rec.json()["id"]
        for _ in range(120):
            st = client.get(f"/api/jobs/{job_id}").json()
            if st["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert st["state"] == "complete", st
        assert st["triangles"] > 0
        scenes = client.get("/api/scenes").json()
        assert any(s["name"] == "demo-room" for s in scenes)


def test_studio_reconstruct_from_pairwise_alignment(tmp_path):
    _make_capture(tmp_path, "a.scanmerge")
    _make_capture(tmp_path, "bb.scanmerge")
    job_id = "0123456789abcdef0123456789abcdef"
    res_dir = tmp_path / "results" / job_id
    res_dir.mkdir(parents=True)
    (res_dir / "alignment.json").write_text(json.dumps({
        "source": "a.scanmerge", "target": "bb.scanmerge",
        "T_target_source": np.eye(4).tolist(),
    }))
    with TestClient(create_app(tmp_path)) as client:
        listed = client.get("/api/results").json()
        assert any(item["id"] == job_id and item["kind"] == "pairwise" for item in listed)
        rec = client.post("/api/reconstruct", headers={"origin": "http://127.0.0.1:8765"}, json={
            "sessions": ["a.scanmerge", "bb.scanmerge"], "network_job": job_id,
            "scene_name": "merged-room", "voxel_mm": 20.0, "colorize": True,
            "bounds": [-0.16, -0.16, -1.08, 0.26, 0.16, -0.92],
        })
        assert rec.status_code == 200
        rid = rec.json()["id"]
        for _ in range(120):
            st = client.get(f"/api/jobs/{rid}").json()
            if st["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert st["state"] == "complete", st
        assert any(s["name"] == "merged-room" for s in client.get("/api/scenes").json())

        # Also test auto-reusing an existing alignment on disk when network_job is omitted,
        # and auto-populating sessions when network_job is specified with empty sessions list.
        rec2 = client.post("/api/reconstruct", headers={"origin": "http://127.0.0.1:8765"}, json={
            "sessions": [], "network_job": job_id, "frame_step": 2,
            "scene_name": "merged-room-auto", "voxel_mm": 20.0, "colorize": False,
            "bounds": [-0.16, -0.16, -1.08, 0.26, 0.16, -0.92],
        })
        assert rec2.status_code == 200
        rid2 = rec2.json()["id"]
        for _ in range(120):
            st2 = client.get(f"/api/jobs/{rid2}").json()
            if st2["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert st2["state"] == "complete", st2


def test_studio_assisted_1tag_icp_alignment(tmp_path):
    from scanmerge3d.markers import dictionary
    from scanmerge3d.capture import projection
    from scanmerge3d.registry import Registry
    K = np.array([[220., 0, 128.], [0, 220., 96.], [0, 0, 1.]])
    tag_img = cv2.aruco.generateImageMarker(dictionary(), 10, 80, borderBits=1)
    # 3D tag 10 square (0.25 m) at z = -1.0 m, plus non-planar room corner depth
    tag_world = np.array([[-0.125, 0.125, -1.0], [0.125, 0.125, -1.0], [0.125, -0.125, -1.0], [-0.125, -0.125, -1.0]])
    src_pts = np.array([[0., 0.], [80., 0.], [80., 80.], [0., 80.]], dtype=np.float32)
    yy, xx = np.mgrid[0:48, 0:64]
    # Static 3D depth map in world space for ref, plus rigid shift for mov
    depth_base = (1.2 + 0.015 * np.abs(xx - 32) + 0.02 * np.abs(yy - 24)).astype("<f4")

    def make_rich_capture(name, delta_x=0.0, rot_deg=0.0, tag_z_jitter=0.0):
        cap = tmp_path / "captures" / name
        seg = cap / "segment_000000"
        ang = np.radians(rot_deg)
        R_shift = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
        T_shift = np.eye(4); T_shift[:3, :3] = R_shift; T_shift[0, 3] = delta_x
        tw = tag_world.copy()
        if tag_z_jitter:
            # Small 1-tag depth/tilt perturbation so initial T0 is ~1-2 deg off and ICP refines it.
            tw[:, 2] += np.array([tag_z_jitter, -tag_z_jitter, -tag_z_jitter, tag_z_jitter])
        for i, cx in enumerate([-0.2, 0.0, 0.2]):
            f = seg / f"frame_{i:08d}"
            f.mkdir(parents=True)
            T = np.eye(4); T[0, 3] = cx
            T_rec = np.linalg.inv(T_shift) @ T
            P_img = projection(K, T)
            q = (P_img @ np.c_[tw, np.ones(4)].T).T
            dst_pts = (q[:, :2] / q[:, 2:]).astype(np.float32)
            canvas = np.full((192, 256, 3), 255, dtype=np.uint8)
            H, _ = cv2.findHomography(src_pts, dst_pts)
            cv2.warpPerspective(cv2.cvtColor(tag_img, cv2.COLOR_GRAY2BGR), H, (256, 192),
                                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_TRANSPARENT, dst=canvas)
            cv2.imwrite(str(f / "rgb.jpg"), canvas)
            depth_base.tofile(f / "depth.f32le")
            np.full((48, 64), 2, dtype=np.uint8).tofile(f / "confidence.u8")
            (f / "frame.json").write_text(json.dumps({
                "index": i, "timestamp_s": float(i + 1), "rgb_width": 256, "rgb_height": 192,
                "intrinsics": K.tolist(), "T_arkit_camera": T_rec.tolist(),
                "depth": {"file": "depth.f32le", "width": 64, "height": 48, "bytes_per_pixel": 4},
                "confidence": {"file": "confidence.u8", "width": 64, "height": 48, "bytes_per_pixel": 1},
            }))
        (cap / "manifest.json").write_text(json.dumps({
            "schema_version": 2, "session_id": f"22222222-2222-2222-2222-22222222222{len(name) % 10}",
            "label": name, "lidar_enabled": True, "state": "complete", "frame_count": 3,
        }))

    make_rich_capture("ref.scanmerge")
    make_rich_capture("mov.scanmerge", delta_x=0.04, rot_deg=1.5, tag_z_jitter=0.008)
    Registry(tmp_path / "markers.sqlite3").save(10, 0.25)
    with TestClient(create_app(tmp_path)) as client:
        r = client.post("/api/jobs", headers={"origin": "http://127.0.0.1:8765"}, json={
            "source": "mov.scanmerge", "target": "ref.scanmerge", "allow_assisted": True,
        })
        assert r.status_code == 200
        jid = r.json()["id"]
        for _ in range(100):
            st = client.get(f"/api/jobs/{jid}").json()
            if st["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert st["state"] == "complete", st
        assert st["alignment"]["mode"] == "assisted_tag_plus_icp"

        # Now incrementally integrate a 3rd capture into the existing pairwise alignment and extend a scene!
        make_rich_capture("third.scanmerge", delta_x=-0.03, rot_deg=-1.0, tag_z_jitter=0.005)
        net = client.post("/api/network", headers={"origin": "http://127.0.0.1:8765"}, json={
            "base_job": jid, "sessions": ["third.scanmerge"], "allow_assisted": True,
        })
        assert net.status_code == 200
        nid = net.json()["id"]
        for _ in range(100):
            nst = client.get(f"/api/jobs/{nid}").json()
            if nst["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert nst["state"] == "complete", nst
        assert nst["network"]["mode"] == "incremental_network"
        assert len(nst["network"]["T_reference_session"]) == 3

        # Build base scene from ref + mov, then extend incrementally with third.scanmerge
        r_base = client.post("/api/reconstruct", headers={"origin": "http://127.0.0.1:8765"}, json={
            "sessions": ["ref.scanmerge", "mov.scanmerge"], "network_job": jid,
            "scene_name": "base-scene", "voxel_mm": 20.0, "colorize": True,
            "bounds": [-0.8, -0.8, -2.0, 0.8, 0.8, -0.5],
        })
        assert r_base.status_code == 200
        bid = r_base.json()["id"]
        for _ in range(120):
            bst = client.get(f"/api/jobs/{bid}").json()
            if bst["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert bst["state"] == "complete", bst

        r_ext = client.post("/api/reconstruct", headers={"origin": "http://127.0.0.1:8765"}, json={
            "sessions": ["third.scanmerge"], "network_job": nid,
            "base_scene": "base-scene", "scene_name": "ext-scene", "voxel_mm": 20.0, "colorize": True,
            "bounds": [-0.8, -0.8, -2.0, 0.8, 0.8, -0.5],
        })
        assert r_ext.status_code == 200
        eid = r_ext.json()["id"]
        for _ in range(120):
            est = client.get(f"/api/jobs/{eid}").json()
            if est["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert est["state"] == "complete", est
        assert est["reused_tiles"] is not None
        sc = client.get("/api/scenes/base-scene").json()
        assert sc["appearance_mode"] == "uv"
        assert sum(t.get("colored_texels", 0) for t in sc["tiles"]) > 0
        glb_uri = next(t["levels"][0]["uri"] for t in sc["tiles"] if t.get("colored_texels", 0) > 0)
        assert client.get(f"/api/scenes/base-scene/asset/{glb_uri}").status_code == 200
        assert "submap_metrics" in nst["network"]
        cal_put = client.put("/api/scans/ref.scanmerge/calibration", headers={"origin": "http://127.0.0.1:8765"}, json={
            "distortion": [-0.05, 0.01, 0.0, 0.0], "device_model": "TestPhone", "source": "calibrated_checkerboard",
        })
        assert cal_put.status_code == 200
        assert client.get("/api/scans/ref.scanmerge/calibration").json()["distortion"][:2] == [-0.05, 0.01]
