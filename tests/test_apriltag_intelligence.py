import json
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from scanmerge3d.capture import extract, projection
from scanmerge3d.marker_network import build_connectivity_graph, evaluate_checkpoints
from scanmerge3d.marker_quality import (
    ALL_MARKER_STATUSES,
    STATUS_DETECTED,
    STATUS_INSUFFICIENT_OBSERVATIONS,
    STATUS_NOT_DETECTED,
    STATUS_READY,
    STATUS_REJECTED,
    STATUS_VALIDATED,
    STATUS_WEAK_GEOMETRY,
    score_marker,
)
from scanmerge3d.markers import dictionary
from scanmerge3d.registry import Registry
from scanmerge3d.studio import create_app
from scanmerge3d.submap_ba import optimize_submaps


def _square_corners(center_xy=(0.0, 0.0, 0.0), size_m=0.10):
    cx, cy, cz = center_xy
    h = size_m / 2.0
    return np.array([
        [cx - h, cy - h, cz],
        [cx + h, cy - h, cz],
        [cx + h, cy + h, cz],
        [cx - h, cy + h, cz],
    ], dtype=float)


def test_marker_quality_all_statuses_and_10_criteria():
    assert len(ALL_MARKER_STATUSES) == 7
    P = np.eye(3, 4)
    pts = np.zeros((4, 2), dtype=float)
    tag_c = _square_corners((0.0, 0.0, -1.5), 0.10)

    r_none = score_marker(1, [])
    assert r_none["status"] == STATUS_NOT_DETECTED
    assert r_none["quality_score"] == 0.0

    r_one = score_marker(1, [(P, pts, np.array([0.0, 0.0, 0.0]))], corners_3d=tag_c)
    assert r_one["status"] == STATUS_DETECTED

    r_two = score_marker(1, [(P, pts, np.array([0.0, 0.0, 0.0])), (P, pts, np.array([0.2, 0.0, 0.0]))], corners_3d=tag_c)
    assert r_two["status"] == STATUS_INSUFFICIENT_OBSERVATIONS

    # 3 nearly overlapping camera centers -> Weak geometry
    r_weak = score_marker(
        1,
        [
            (P, pts, np.array([0.0, 0.0, 0.0])),
            (P, pts, np.array([0.01, 0.0, 0.0])),
            (P, pts, np.array([0.02, 0.0, 0.0])),
        ],
        corners_3d=tag_c,
        min_baseline_m=0.08,
    )
    assert r_weak["status"] == STATUS_WEAK_GEOMETRY

    r_rej = score_marker(
        1,
        [
            (P, pts, np.array([-0.3, 0.0, 0.0])),
            (P, pts, np.array([0.0, 0.2, 0.0])),
            (P, pts, np.array([0.3, 0.0, 0.0])),
        ],
        rejection_reason="Tag reprojection error exceeds limit",
    )
    assert r_rej["status"] == STATUS_REJECTED
    assert r_rej["quality_score"] <= 25.0

    good_views = [
        (P, pts, np.array([-0.4, -0.1, 0.0])),
        (P, pts, np.array([0.0, 0.3, 0.0])),
        (P, pts, np.array([0.4, -0.1, 0.0])),
        (P, pts, np.array([0.2, 0.25, 0.2])),
    ]
    r_ready = score_marker(
        1, good_views, size_m=0.10, corners_3d=tag_c,
        reprojection_error_px=0.5, decision_margins=[55.0] * 4, hammings=[0] * 4, focal_px=1000.0,
    )
    assert r_ready["status"] == STATUS_READY
    assert r_ready["quality_score"] > 70.0
    for key in (
        "observation_count", "mean_decision_margin", "mean_hamming", "reprojection_error_px",
        "camera_baseline_m", "viewpoint_diversity_deg", "mean_viewing_angle_deg",
        "marker_size_consistency", "spatial_distribution", "estimated_uncertainty_m",
    ):
        assert r_ready[key] is not None

    r_val = score_marker(
        1, good_views, size_m=0.10, corners_3d=tag_c,
        reprojection_error_px=0.5, decision_margins=[55.0] * 4, hammings=[1] * 4, focal_px=1000.0,
        validated=True,
    )
    assert r_val["status"] == STATUS_VALIDATED
    assert r_val["quality_score"] < r_ready["quality_score"]


def test_registry_is_checkpoint_migration_and_persistence(tmp_path):
    db_path = tmp_path / "markers.sqlite3"
    # Simulate an older DB created without `is_checkpoint`
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE markers (tag_id INTEGER PRIMARY KEY, measured_size_m REAL NOT NULL, "
            "floor TEXT NOT NULL DEFAULT '', room TEXT NOT NULL DEFAULT '', "
            "x_m REAL, y_m REAL, z_m REAL, yaw_deg REAL, note TEXT NOT NULL DEFAULT '', "
            "updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.execute("INSERT INTO markers(tag_id, measured_size_m) VALUES (1, 0.1)")
    reg = Registry(db_path)
    reg.save(tag_id=9, measured_size_m=0.10, x_m=1.0, y_m=0.0, z_m=-1.5, is_checkpoint=True)
    listed = {m["tag_id"]: m for m in reg.list()}
    assert listed[1]["is_checkpoint"] is False
    assert listed[9]["is_checkpoint"] is True


def test_connectivity_graph_strong_marginal_weak_rejected_disconnected_and_checkpoints():
    # Base 4 well-conditioned non-collinear markers (tags 1..4)
    base_corners = {
        "1": _square_corners((0.0, 0.0, -1.5)),
        "2": _square_corners((1.2, 0.0, -1.5)),
        "3": _square_corners((0.0, 1.2, -1.5)),
        "4": _square_corners((1.2, 1.2, -1.5)),
        # Marginally connected marker set (only 3 collinear markers to session C if subset)
        "5": _square_corners((0.6, 0.6, -1.5)),
        "6": _square_corners((0.6, 1.8, -1.5)),
    }
    # Displaced by known SE(3) for session B, exact for A
    T_ab = np.eye(4)
    T_ab[:3, 3] = np.array([0.25, -0.1, 0.05])
    T_ab_inv = np.linalg.inv(T_ab)

    def _xform(c_map, T):
        R, t = T[:3, :3], T[:3, 3]
        return {k: (v @ R.T + t).tolist() for k, v in c_map.items()}

    # Surveyed checkpoint tag 99 at (0.5, 0.5, -1.5)
    cp99_world = _square_corners((0.5, 0.5, -1.5))

    sessions = {
        "ref.scanmerge": {
            "session_id": "s-ref",
            "corners": {k: base_corners[k].tolist() for k in ("1", "2", "3", "4")},
            "checkpoint_corners": {"99": cp99_world.tolist()},
            "rejected_tags": {},
            "marker_reports": {k: {"status": STATUS_READY, "quality_score": 88.0} for k in ("1", "2", "3", "4")},
        },
        "good_b.scanmerge": {
            "session_id": "s-b",
            "corners": _xform({k: base_corners[k] for k in ("1", "2", "3", "4", "5", "6")}, T_ab_inv),
            "checkpoint_corners": _xform({"99": cp99_world}, T_ab_inv),
            "rejected_tags": {},
            "marker_reports": {k: {"status": STATUS_READY, "quality_score": 82.0} for k in ("1", "2", "3", "4")},
        },
        "weak_c.scanmerge": {
            "session_id": "s-c",
            "corners": {k: base_corners[k].tolist() for k in ("1", "2")},  # only 2 tags -> weak link
            "checkpoint_corners": {},
            "rejected_tags": {},
            "marker_reports": {"1": {"status": STATUS_WEAK_GEOMETRY, "quality_score": 40.0}},
        },
        "isolated_d.scanmerge": {
            "session_id": "s-d",
            "corners": {"7": _square_corners((3.0, 0.0, -2.0)).tolist()},
            "checkpoint_corners": {},
            "rejected_tags": {},
            "marker_reports": {},
        },
    }
    registry = {
        "family": "tag36h11",
        "markers": [
            *[{"tag_id": tid, "measured_size_m": 0.10, "is_checkpoint": False} for tid in (1, 2, 3, 4, 5, 6, 7)],
            {"tag_id": 99, "measured_size_m": 0.10, "is_checkpoint": True, "x_m": 0.5, "y_m": 0.5, "z_m": -1.5},
        ],
    }
    network_stub = {
        "reference": "ref.scanmerge",
        "T_reference_session": {
            "ref.scanmerge": np.eye(4).tolist(),
            "good_b.scanmerge": T_ab.tolist(),
        },
        "disconnected": ["weak_c.scanmerge", "isolated_d.scanmerge"],
        "edges": [
            {
                "a": "ref.scanmerge",
                "b": "good_b.scanmerge",
                "inlier_tags": ["1", "2", "3", "4"],
                "pairwise_rmse_m": 0.001,
                "consistent": True,
            }
        ],
    }

    graph = build_connectivity_graph(sessions, registry, network=network_stub)
    assert graph["target_shared_markers"] == [4, 6]
    assert graph["minimum_required_shared_markers"] == 3
    assert "isolated_d.scanmerge" in graph["disconnected_sessions"]
    assert "weak_c.scanmerge" in graph["disconnected_sessions"]

    edges_by_pair = {(e["a"], e["b"]): e for e in graph["edges"]}
    e_ref_b = edges_by_pair[("good_b.scanmerge", "ref.scanmerge")]
    assert e_ref_b["quality"] == "strong"
    assert e_ref_b["accepted_marker_count"] == 4

    e_ref_c = edges_by_pair[("ref.scanmerge", "weak_c.scanmerge")]
    assert e_ref_c["quality"] == "weak"
    assert any(r["type"] == "insufficient_shared_markers" for r in graph["recommendations"])
    assert any(r["type"] == "disconnected_session" for r in graph["recommendations"])

    # Independent checkpoint passed (surveyed_xyz within 25 mm)
    val = graph["independent_validation"]
    assert val["status"] == "validated"
    assert val["checkpoint_ids"] == [99]
    assert val["max_error_m"] < 1e-4

    # Checkpoint moved by 0.10 m must fail independent validation without poisoning poses
    sessions_bad_cp = json.loads(json.dumps(sessions))
    sessions_bad_cp["good_b.scanmerge"]["checkpoint_corners"]["99"] = (cp99_world - T_ab[:3, 3] + np.array([0.10, 0, 0])).tolist()
    bad_val = evaluate_checkpoints(sessions_bad_cp, registry, {"ref.scanmerge": np.eye(4), "good_b.scanmerge": T_ab})
    assert bad_val["status"] == "failed"
    assert bad_val["max_error_m"] >= 0.09


def _make_tag_capture_with_checkpoint(root: Path, name: str, tag_ids: list[int], offset_x: float = 0.0):
    cap = root / "captures" / name
    seg = cap / "segment_000000"
    board_dict = dictionary()
    src_pts = np.array([[0, 0], [140, 0], [140, 140], [0, 140]], dtype=np.float32)
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    layout = {
        10: (-0.32, -0.22, -1.6),
        11: (0.32, -0.22, -1.6),
        12: (-0.32, 0.22, -1.6),
        13: (0.32, 0.22, -1.6),
        99: (0.00, 0.00, -1.6),
    }
    cam_offsets = [(-0.22, 0.0, 0.0), (0.0, 0.18, 0.0), (0.22, -0.05, 0.05)]
    h = 0.06
    for i, (cx, cy, cz) in enumerate(cam_offsets):
        f = seg / f"frame_{i:08d}"
        f.mkdir(parents=True)
        canvas = np.full((480, 640, 3), 240, dtype=np.uint8)
        detections = []
        T_true = np.eye(4)
        T_true[:3, 3] = np.array([cx, cy, cz])
        T_world_s2 = np.eye(4)
        T_world_s2[0, 3] = offset_x
        T_arkit_cam = np.linalg.inv(T_world_s2) @ T_true
        P = projection(K, T_true)
        for tid in tag_ids:
            wx, wy, wz = layout[tid]
            w_corners = np.array([
                [wx - h, wy + h, wz],
                [wx + h, wy + h, wz],
                [wx + h, wy - h, wz],
                [wx - h, wy - h, wz],
            ], dtype=float)
            q = (P @ np.c_[w_corners, np.ones(4)].T).T
            dst_pts = (q[:, :2] / q[:, 2:]).astype(np.float32)
            tag_img = cv2.aruco.generateImageMarker(board_dict, tid, 140)
            H, _ = cv2.findHomography(src_pts, dst_pts)
            cv2.warpPerspective(
                cv2.cvtColor(tag_img, cv2.COLOR_GRAY2BGR),
                H,
                (640, 480),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_TRANSPARENT,
                dst=canvas,
            )
            center = dst_pts.mean(axis=0)
            detections.append({
                "id": tid,
                "hamming": 0,
                "decision_margin": 60.0,
                "center_px": [float(center[0]), float(center[1])],
                "corners_px": dst_pts.tolist(),
            })
        cv2.imwrite(str(f / "rgb.jpg"), canvas)
        np.full((48, 64), 1.6, dtype="<f4").tofile(f / "depth.f32le")
        np.full((48, 64), 2, dtype=np.uint8).tofile(f / "confidence.u8")
        (f / "frame.json").write_text(json.dumps({
            "index": i,
            "timestamp_s": float(i + 1),
            "rgb_width": 640,
            "rgb_height": 480,
            "intrinsics": K.tolist(),
            "T_arkit_camera": T_arkit_cam.tolist(),
            "depth": {"file": "depth.f32le", "width": 64, "height": 48, "bytes_per_pixel": 4},
            "confidence": {"file": "confidence.u8", "width": 64, "height": 48, "bytes_per_pixel": 1},
            "quality": {"mode": "adaptive", "sharpness": 20.0, "speed_m_s": 0.05, "angular_speed_deg_s": 2.0},
        }))
        (f / "apriltags.json").write_text(json.dumps({
            "schema_version": 1, "family": "tag36h11", "image_width": 640, "image_height": 480,
            "detections": detections,
        }))
    (cap / "manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "session_id": f"22222222-2222-2222-2222-{abs(hash(name)) % 10**12:012d}",
        "label": name,
        "lidar_enabled": True,
        "state": "complete",
        "frame_count": len(cam_offsets),
    }))
    return cap


def test_capture_extract_and_submap_ba_exclude_checkpoint(tmp_path):
    cap = _make_tag_capture_with_checkpoint(tmp_path, "s1.scanmerge", [10, 11, 12, 13, 99])
    cap2 = _make_tag_capture_with_checkpoint(tmp_path, "s2.scanmerge", [10, 11, 12, 13, 99], offset_x=0.3)
    registry = {
        "family": "tag36h11",
        "markers": [
            {"tag_id": 10, "measured_size_m": 0.12, "is_checkpoint": False},
            {"tag_id": 11, "measured_size_m": 0.12, "is_checkpoint": False},
            {"tag_id": 12, "measured_size_m": 0.12, "is_checkpoint": False},
            {"tag_id": 13, "measured_size_m": 0.12, "is_checkpoint": False},
            {"tag_id": 99, "measured_size_m": 0.12, "is_checkpoint": True},
            {"tag_id": 55, "measured_size_m": 0.12, "is_checkpoint": False},  # Not detected in scene
        ],
    }
    ext = extract(cap, registry)
    assert "99" not in ext["corners"]
    assert "99" in ext["checkpoint_corners"]
    assert ext["marker_reports"]["55"]["status"] == STATUS_NOT_DETECTED
    assert ext["marker_reports"]["10"]["status"] == STATUS_READY

    # submap_ba must exclude checkpoint 99 from optimized landmarks
    T2 = np.eye(4)
    T2[0, 3] = 0.3
    ba = optimize_submaps(
        {"s1.scanmerge": cap, "s2.scanmerge": cap2},
        {"s1.scanmerge": np.eye(4), "s2.scanmerge": T2},
        registry,
        "s1.scanmerge",
    )
    assert "99" not in ba.get("landmarks", {})


def test_studio_marker_checkpoint_and_network_graph_endpoint(tmp_path):
    _make_tag_capture_with_checkpoint(tmp_path, "s1.scanmerge", [10, 11, 12, 13, 99])
    _make_tag_capture_with_checkpoint(tmp_path, "s2.scanmerge", [10, 11, 12, 13, 99], offset_x=0.3)
    with TestClient(create_app(tmp_path)) as client:
        for tid in (10, 11, 12, 13):
            r = client.put(
                f"/api/markers/{tid}",
                headers={"origin": "http://127.0.0.1:8765"},
                json={"tag_id": tid, "measured_size_m": 0.12, "is_checkpoint": False},
            )
            assert r.status_code == 200
        r_cp = client.put(
            "/api/markers/99",
            headers={"origin": "http://127.0.0.1:8765"},
            json={"tag_id": 99, "measured_size_m": 0.12, "is_checkpoint": True},
        )
        assert r_cp.status_code == 200
        markers = {m["tag_id"]: m for m in client.get("/api/markers").json()}
        assert markers[99]["is_checkpoint"] is True

        g_resp = client.get("/api/network/graph", params={"sessions": "s1.scanmerge,s2.scanmerge"})
        assert g_resp.status_code == 200
        g = g_resp.json()
        assert len(g["nodes"]) == 2
        assert len(g["edges"]) == 1
        assert g["edges"][0]["accepted_marker_count"] == 4
        assert g["edges"][0]["quality"] == "strong"
        assert g["independent_validation"]["checkpoint_ids"] == [99]

        net_resp = client.post(
            "/api/network",
            headers={"origin": "http://127.0.0.1:8765"},
            json={
                "reference": "s1.scanmerge",
                "sessions": ["s1.scanmerge", "s2.scanmerge"],
                "allow_assisted": False,
                "bundle_adjust": True,
            },
        )
        assert net_resp.status_code == 200
        job_id = net_resp.json()["id"]
        st = None
        for _ in range(120):
            st = client.get(f"/api/jobs/{job_id}").json()
            if st["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert st["state"] == "complete", st
        net_json = st["network"]
        assert "marker_connectivity" in net_json
        assert net_json["independent_validation"]["checkpoint_ids"] == [99]
        assert net_json["independent_validation"]["status"] == "validated"


def test_connectivity_graph_marginal_rejected_and_withheld_checkpoint():
    # Collinear 3 tags between s_a and s_b -> marginal quality with weak geometry recommendation
    collinear = {
        "1": _square_corners((0.0, 0.0, -1.5)),
        "2": _square_corners((0.5, 0.0, -1.5)),
        "3": _square_corners((1.0, 0.0, -1.5)),
    }
    # Conflicting geometry for s_a vs s_conflict
    conflict = {
        "1": _square_corners((0.0, 0.0, -1.5)),
        "2": _square_corners((0.5, 0.5, -1.5)),  # moved tag 2 relative to tag 1 & 3
        "3": _square_corners((1.0, 0.0, -1.5)),
    }
    cp_withheld = _square_corners((0.2, 0.7, -1.5))
    sessions = {
        "a.scanmerge": {
            "session_id": "sa",
            "corners": {k: v.tolist() for k, v in collinear.items()},
            "checkpoint_corners": {"88": cp_withheld.tolist()},
            "rejected_tags": {},
            "marker_reports": {},
        },
        "b.scanmerge": {
            "session_id": "sb",
            "corners": {k: v.tolist() for k, v in collinear.items()},
            "checkpoint_corners": {"88": (cp_withheld + np.array([0.005, 0.0, 0.0])).tolist()},
            "rejected_tags": {},
            "marker_reports": {},
        },
        "c.scanmerge": {
            "session_id": "sc",
            "corners": {k: v.tolist() for k, v in conflict.items()},
            "checkpoint_corners": {},
            "rejected_tags": {},
            "marker_reports": {},
        },
    }
    reg = {
        "family": "tag36h11",
        "markers": [
            *[{"tag_id": t, "measured_size_m": 0.10, "is_checkpoint": False} for t in (1, 2, 3)],
            {"tag_id": 88, "measured_size_m": 0.10, "is_checkpoint": True},
        ],
    }
    g = build_connectivity_graph(
        sessions,
        reg,
        network={
            "reference": "a.scanmerge",
            "T_reference_session": {"a.scanmerge": np.eye(4).tolist(), "b.scanmerge": np.eye(4).tolist()},
            "disconnected": ["c.scanmerge"],
            "edges": [{"a": "a.scanmerge", "b": "b.scanmerge", "inlier_tags": ["1", "2", "3"], "pairwise_rmse_m": 0.0, "consistent": True}],
        },
    )
    pair_map = {(e["a"], e["b"]): e for e in g["edges"]}
    assert pair_map[("a.scanmerge", "b.scanmerge")]["quality"] == "marginal"
    assert pair_map[("a.scanmerge", "c.scanmerge")]["quality"] == "rejected"
    assert any(r["type"] == "marginal_connectivity" for r in g["recommendations"])
    assert any(r["type"] == "conflicting_markers" for r in g["recommendations"])
    val = g["independent_validation"]
    assert val["status"] == "validated"
    assert val["evaluated"][0]["mode"] == "cross_session_withheld"
