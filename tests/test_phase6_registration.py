import json
import subprocess
import sys
from pathlib import Path

import cv2
import ezdxf
import numpy as np
import pytest
from fastapi.testclient import TestClient

from scanmerge3d.cad_registration import (
    build_cad_visual_comparison,
    register_cad_to_scan,
    validate_cad_transform,
)
from scanmerge3d.capture import projection
from scanmerge3d.markers import dictionary
from scanmerge3d.refinement_gate import apply_submap_proposal, metric_pose
from scanmerge3d.studio import create_app
from scanmerge3d.submap_ba import (
    hierarchical_optimize_submaps,
    interpolate_submap_correction,
    optimize_submaps,
    partition_submaps,
)
from scanmerge3d.tiles import index_frames
from scanmerge3d.validation_workspace import (
    MEASUREMENT_TYPES,
    ValidationWorkspace,
    generate_validation_report,
)


def _write_synthetic_capture(
    cap: Path,
    drifts: list[tuple[float, float, float]],
    *,
    frames_per_block: int = 5,
    x_shift: float = 0.0,
) -> int:
    K = np.array([[220.0, 0.0, 127.5], [0.0, 220.0, 95.5], [0.0, 0.0, 1.0]])
    tags_spec = [
        (1, np.array([[-0.30, 0.15, -1.2], [-0.14, 0.15, -1.2], [-0.14, -0.01, -1.2], [-0.30, -0.01, -1.2]])),
        (2, np.array([[0.10, 0.15, -1.2], [0.26, 0.15, -1.2], [0.26, -0.01, -1.2], [0.10, -0.01, -1.2]])),
        (3, np.array([[-0.10, -0.10, -1.35], [0.06, -0.10, -1.35], [0.06, -0.26, -1.35], [-0.10, -0.26, -1.35]])),
    ]
    tag_imgs = {tid: cv2.aruco.generateImageMarker(dictionary(), tid, 140) for tid, _ in tags_spec}
    src_pts = np.array([[0, 0], [140, 0], [140, 140], [0, 140]], dtype=np.float32)
    total = len(drifts) * frames_per_block
    xs_cam = np.linspace(-0.08 + x_shift, 0.08 + x_shift, total)
    ys_cam = np.array([0.0, 0.04, -0.04] * ((total // 3) + 2))[:total]
    idx = 0
    for sm_i, (dx_d, dz_d, dyaw_d) in enumerate(drifts):
        seg = cap / f"segment_{sm_i:06d}"
        ang = np.radians(dyaw_d)
        R_err = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
        T_err = np.eye(4)
        T_err[:3, :3] = R_err
        T_err[0, 3] = dx_d
        T_err[2, 3] = dz_d
        for _ in range(frames_per_block):
            f = seg / f"frame_{idx:08d}"
            f.mkdir(parents=True)
            T_true = np.eye(4)
            T_true[0, 3] = float(xs_cam[idx])
            T_true[1, 3] = float(ys_cam[idx])
            T_true[2, 3] = 0.04 * (idx % 3)
            T_recorded = np.linalg.inv(T_err) @ T_true

            P_true = projection(K, T_true)
            canvas = np.full((192, 256, 3), 240, dtype=np.uint8)
            detections = []
            for tid, tag_world in tags_spec:
                q = (P_true @ np.c_[tag_world, np.ones(4)].T).T
                dst_pts = (q[:, :2] / q[:, 2:]).astype(np.float32)
                H, _ = cv2.findHomography(src_pts, dst_pts)
                cv2.warpPerspective(
                    cv2.cvtColor(tag_imgs[tid], cv2.COLOR_GRAY2BGR),
                    H,
                    (256, 192),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_TRANSPARENT,
                    dst=canvas,
                )
                detections.append({"id": tid, "corners_px": dst_pts.tolist()})
            cv2.imwrite(str(f / "rgb.jpg"), canvas)

            yy, xx = np.mgrid[0:48, 0:64]
            u = (xx + 0.5) * 256 / 64 - 0.5
            v = (yy + 0.5) * 192 / 48 - 0.5
            ray_cv = np.linalg.solve(K, np.vstack([u.ravel(), v.ravel(), np.ones(u.size)]))
            ray_arkit = (ray_cv.T * [1.0, -1.0, -1.0]) @ T_true[:3, :3].T
            ox, _, oz = T_true[:3, 3]
            dz_front = (-1.2 - oz) / np.where(ray_arkit[:, 2] < -1e-6, ray_arkit[:, 2], -1e-6)
            dx_side = (-0.35 - ox) / np.where(ray_arkit[:, 0] < -1e-6, ray_arkit[:, 0], -1e-6)
            valid_front = (ray_arkit[:, 2] < -1e-6) & (dz_front > 0.15)
            valid_side = (ray_arkit[:, 0] < -1e-6) & (dx_side > 0.15)
            d_hit = np.where(valid_front, dz_front, 5.0)
            d_hit = np.where(valid_side & (dx_side < d_hit), dx_side, d_hit)
            d_hit.reshape(48, 64).astype("<f4").tofile(f / "depth.f32le")
            np.full((48, 64), 2, dtype=np.uint8).tofile(f / "confidence.u8")

            (f / "frame.json").write_text(json.dumps({
                "index": idx,
                "timestamp_s": float(idx + 1),
                "rgb_width": 256,
                "rgb_height": 192,
                "intrinsics": K.tolist(),
                "T_arkit_camera": T_recorded.tolist(),
                "depth": {"file": "depth.f32le", "width": 64, "height": 48, "bytes_per_pixel": 4},
                "confidence": {"file": "confidence.u8", "width": 64, "height": 48, "bytes_per_pixel": 1},
            }))
            (f / "apriltags.json").write_text(json.dumps({
                "schema_version": 1,
                "family": "tag36h11",
                "image_width": 256,
                "image_height": 192,
                "detections": detections,
            }))
            idx += 1

    (cap / "manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "session_id": f"44444444-4444-4444-4444-{idx:012d}",
        "state": "complete",
        "frame_count": idx,
    }))
    return idx


# ---------------------------------------------------------------------------
# Phase 6.1: Adaptive partitioning, interpolation, uncertainty, hierarchy
# ---------------------------------------------------------------------------

def test_adaptive_partition_and_smooth_interpolation(tmp_path):
    cap = tmp_path / "adaptive.scanmerge"
    # Create frames with an abrupt translation jump between blocks so adaptive partitioning splits cleanly
    seg = cap / "segment_000000"
    idx = 0
    for block, base_x in enumerate([0.0, 1.5, 3.0]):
        for local in range(5):
            f = seg / f"frame_{idx:08d}"
            f.mkdir(parents=True)
            T = np.eye(4)
            T[0, 3] = base_x + 0.05 * local
            (f / "frame.json").write_text(json.dumps({
                "index": idx, "timestamp_s": float(idx), "T_arkit_camera": T.tolist(),
            }))
            idx += 1

    (cap / "manifest.json").write_text(json.dumps({"schema_version": 2, "session_id": "11111111-1111-1111-1111-111111111111", "state": "complete", "frame_count": idx}))
    sms = partition_submaps(
        cap, frames_per_submap=12, adaptive=True, min_submap_frames=4, motion_threshold_m=0.8
    )
    assert len(sms) == 3
    assert [(s["index_lo"], s["index_hi"]) for s in sms] == [(0, 4), (5, 9), (10, 14)]

    # Verify SLERP SE(3) interpolation between submap 0 (identity) and submap 1 (+0.20m X, 20 deg Y rotation)
    ang = np.radians(20.0)
    T1 = np.eye(4)
    T1[:3, :3] = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    T1[0, 3] = 0.20
    entries = [
        {"segment": "segment_000000", "index_lo": 0, "index_hi": 4, "M": np.eye(4).tolist()},
        {"segment": "segment_000000", "index_lo": 5, "index_hi": 9, "M": T1.tolist()},
    ]
    T_mid_left = interpolate_submap_correction(entries, "segment_000000", 4, transition_frames=2)
    T_mid_right = interpolate_submap_correction(entries, "segment_000000", 5, transition_frames=2)
    T_interior = interpolate_submap_correction(entries, "segment_000000", 9, transition_frames=2)
    metric_pose(T_mid_left)
    metric_pose(T_mid_right)
    # Boundary transition strictly sits between 0 and 0.20m and increases smoothly across boundary
    assert 0.01 < T_mid_left[0, 3] < T_mid_right[0, 3] < 0.19
    assert T_interior[0, 3] == pytest.approx(0.20, abs=1e-6)


def test_hierarchical_submap_ba_uncertainty_and_degeneracy_gate(tmp_path):
    cap_a = tmp_path / "room_a.scanmerge"
    cap_b = tmp_path / "room_b.scanmerge"
    _write_synthetic_capture(cap_a, [(0.0, 0.0, 0.0), (0.02, 0.01, 0.6)], frames_per_block=5)
    _write_synthetic_capture(cap_b, [(0.015, -0.01, -0.4), (0.03, 0.015, 0.5)], frames_per_block=5, x_shift=0.05)
    reg = {"family": "tag36h11", "markers": [{"tag_id": i, "measured_size_m": 0.16} for i in (1, 2, 3)]}

    res = hierarchical_optimize_submaps(
        {"room_a.scanmerge": cap_a, "room_b.scanmerge": cap_b},
        {"room_a.scanmerge": np.eye(4), "room_b.scanmerge": np.eye(4)},
        reg,
        "room_a.scanmerge",
        level="building",
        hierarchy_metadata={
            "room_a.scanmerge": {"room": "R1", "floor": "F1", "building": "Main"},
            "room_b.scanmerge": {"room": "R2", "floor": "F1", "building": "Main"},
        },
        frames_per_submap=5,
        adaptive_partition=False,
        max_nfev=60,
    )
    m = res["metrics"]
    assert m["converged"]
    assert m["hierarchy_levels_executed"] == ["room", "floor", "building"]
    assert m["condition_number"] is not None and np.isfinite(m["condition_number"])
    assert m["mean_translation_sigma_m"] is not None and m["mean_translation_sigma_m"] >= 0.0
    assert m["mean_rotation_sigma_deg"] is not None and m["mean_rotation_sigma_deg"] >= 0.0
    assert m["degenerate"] is False

    # Verify fail-closed acceptance on well-conditioned BA and rejection when degenerate
    net_good = {
        "reference": "room_a.scanmerge",
        "units": "m",
        "ready_for_export": True,
        "disconnected": [],
        "optimizer_converged": True,
        "edges": [{"a": "room_a.scanmerge", "b": "room_b.scanmerge", "consistent": True}],
        "T_reference_session": {
            "room_a.scanmerge": np.eye(4).tolist(),
            "room_b.scanmerge": np.eye(4).tolist(),
        },
    }
    assert apply_submap_proposal(net_good, res) is True
    assert net_good["submap_validation"]["accepted"] is True

    net_bad = {
        "reference": "room_a.scanmerge",
        "units": "m",
        "ready_for_export": True,
        "disconnected": [],
        "optimizer_converged": True,
        "edges": [{"a": "room_a.scanmerge", "b": "room_b.scanmerge", "consistent": True}],
        "T_reference_session": {
            "room_a.scanmerge": np.eye(4).tolist(),
            "room_b.scanmerge": np.eye(4).tolist(),
        },
    }
    bad_proposal = {
        "submap_corrections": res["submap_corrections"],
        "landmarks": res["landmarks"],
        "metrics": {**m, "degenerate": True, "degeneracy_reasons": ["singular_jacobian_hessian"]},
    }
    assert apply_submap_proposal(net_bad, bad_proposal) is False
    assert net_bad["submap_validation"]["accepted"] is False
    assert "singular_jacobian_hessian" in net_bad["submap_validation"]["reason"].lower()

    # Verify smooth interpolation wired cleanly through tiles.index_frames
    net_interp = {
        "ready_for_export": True,
        "reference": "room_a.scanmerge",
        "T_reference_session": {"room_a.scanmerge": np.eye(4).tolist()},
        "submap_corrections": res["submap_corrections"],
        "interpolate_submaps": True,
    }
    frames_interp, _ = index_frames([cap_a], net_interp, 1)
    assert len(frames_interp) == 10
    for f in frames_interp:
        metric_pose(f[3])


# ---------------------------------------------------------------------------
# Phase 6.2: CAD-to-scan registration & 4-layer visual comparison
# ---------------------------------------------------------------------------

def test_cad_registration_rigid_similarity_guard_and_checkpoints():
    ang = np.radians(28.0)
    R_true = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    t_true = np.array([1.25, -0.75])
    cad_pts = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0], [2.0, 1.5]])
    scan_xy = (cad_pts @ R_true.T) + t_true

    controls = [
        {"id": f"c{i}", "cad": cad_pts[i].tolist(), "scan": [float(scan_xy[i, 0]), 0.0, float(scan_xy[i, 1])]}
        for i in range(4)
    ]
    checkpoints = [
        {"id": "chk_mid", "cad": cad_pts[4].tolist(), "scan": [float(scan_xy[4, 0] + 0.008), 0.0, float(scan_xy[4, 1])]}
    ]

    reg = register_cad_to_scan(controls, checkpoints, planar_2d=True)
    assert reg["within_threshold"] is True
    assert reg["mode"] == "rigid_metric"
    assert reg["scale_m_per_cad_unit"] == pytest.approx(1.0, abs=1e-9)
    assert reg["fitted_control_residuals"]["rmse_m"] < 1e-6
    assert reg["independent_checkpoint_errors"]["rmse_m"] == pytest.approx(0.008, abs=1e-5)

    # Similarity scaling MUST fail unless uncalibrated_drawing=True AND allow_similarity=True
    with pytest.raises(ValueError, match="uncalibrated_drawing=True"):
        register_cad_to_scan(controls, allow_similarity=True, uncalibrated_drawing=False)

    # When drawing truly is uncalibrated (e.g. half-scale drawing), similarity fits exact scale cleanly
    uncal_controls = [
        {"id": f"u{i}", "cad": (cad_pts[i] * 0.5).tolist(), "scan": [float(scan_xy[i, 0]), 0.0, float(scan_xy[i, 1])]}
        for i in range(4)
    ]
    reg_sim = register_cad_to_scan(uncal_controls, planar_2d=True, allow_similarity=True, uncalibrated_drawing=True)
    assert reg_sim["mode"] == "uncalibrated_similarity_fit"
    assert reg_sim["scale_m_per_cad_unit"] == pytest.approx(2.0, rel=1e-4)

    # Checkpoint duplicating a control ID must raise
    with pytest.raises(ValueError, match="unique"):
        register_cad_to_scan(controls, [{"id": "c0", "cad": [0, 0], "scan": [0, 0, 0]}])

    # Duplicate coordinates under a different ID must also raise
    with pytest.raises(ValueError, match="duplicates"):
        register_cad_to_scan(controls, [{"id": "dup_pt", "cad": [0, 0], "scan": [0, 0, 0]}])

    # Non-metric / scaled transformation fails validate_cad_transform
    bad_T = np.eye(4)
    bad_T[:3, :3] *= 1.05
    with pytest.raises(ValueError, match="Scale change is forbidden"):
        validate_cad_transform(bad_T, allow_similarity=False)


def test_cad_visual_comparison_four_layers(tmp_path):
    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 6  # meters
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (4, 0), (4, 3), (0, 3), (0, 0)], dxfattribs={"layer": "WALLS"})
    dxf_path = tmp_path / "hall.dxf"
    doc.saveas(dxf_path)

    # Note CAD XY -> Scan XZ via identity [x, 0, y] when T_scan_cad maps CAD(x, y, 0) -> (x, 0, y)
    T_cad_to_xz = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    lidar_fp = {
        "walls": [
            {"start": [0.02, 0.0], "end": [4.02, 0.0]},
            {"start": [4.02, 0.0], "end": [4.02, 3.0]},
        ]
    }
    roomplan_model = {
        "walls": [{"start": [0.0, 0.05], "end": [4.0, 0.05]}]
    }
    scene_model = {
        "mesh": {"vertices": [[0.0, 0.0, 0.0], [2.0, 0.5, 0.0], [4.0, 0.0, 3.0]]}
    }

    cmp_res = build_cad_visual_comparison(
        dxf_path,
        T_scan_cad=T_cad_to_xz,
        lidar_floorplan=lidar_fp,
        roomplan_model=roomplan_model,
        reconstruction_scene=scene_model,
    )
    assert set(cmp_res["layers"].keys()) == {
        "cad_original",
        "lidar_derived",
        "roomplan",
        "registered_reconstruction",
    }
    assert all(len(layer["polylines"]) >= 1 for layer in cmp_res["layers"].values())
    assert cmp_res["cad_to_lidar_vertex_discrepancy"]["rmse_m"] is not None
    assert cmp_res["cad_to_lidar_vertex_discrepancy"]["rmse_m"] < 0.03


# ---------------------------------------------------------------------------
# Phase 6.3: Independent measurement validation workspace & report separation
# ---------------------------------------------------------------------------

def test_validation_workspace_all_measurement_types_and_residual_separation(tmp_path):
    store_path = tmp_path / "validation_measurements.json"
    ws = ValidationWorkspace(store_path)

    samples = [
        {"type": "laser_distance", "label": "bay_1", "measured_distance_m": 4.000, "reconstructed_value_m": 4.010},
        {"type": "scale_bar", "label": "bar_a", "reference_length_m": 1.000, "reconstructed_value_m": 1.002},
        {"type": "surveyed_marker", "label": "tm_10", "reference_xyz_m": [1.0, 0.0, 2.0], "observed_xyz_m": [1.006, 0.0, 2.008]},
        {"type": "independent_checkpoint", "label": "cp_11", "reference_xyz_m": [0.0, 0.0, 3.0], "observed_xyz_m": [0.004, 0.003, 3.0]},
        {"type": "machine_dimension", "label": "press_width", "measured_dimension_m": 2.200, "reconstructed_value_m": 2.205},
        {"type": "floor_elevation", "label": "datum_b", "reference_elevation_m": 0.0, "observed_elevation_m": -0.003},
    ]
    for s in samples:
        added = ws.add(s)
        assert "id" in added

    ws_reloaded = ValidationWorkspace(store_path)
    items = ws_reloaded.list()
    assert len(items) == 6
    assert set(i["type"] for i in items) == set(MEASUREMENT_TYPES)

    report = generate_validation_report(
        items,
        fitted_residuals={"submap_reproj_rmse_px": 0.35, "submap_icp_rmse_m": 0.0012},
        uncertainty_indicators={"ba_condition_number": 120.5, "mean_translation_sigma_m": 0.0015},
    )
    summary = report["independent_accuracy"]
    assert summary["count"] == 6
    assert summary["mean_absolute_error_m"] == pytest.approx((0.010 + 0.002 + 0.010 + 0.005 + 0.005 + 0.003) / 6.0, abs=1e-5)
    assert summary["max_error_m"] == pytest.approx(0.010, abs=1e-5)
    assert summary["p95_error_m"] is not None and summary["median_error_m"] is not None
    assert summary["signed_systematic_errors"]["mean_signed_m"] is not None
    # Strictly separated fields
    assert report["fitted_optimization_residuals_not_independent_accuracy"]["submap_reproj_rmse_px"] == 0.35
    assert "internal objective agreement only" in report["epistemic_notice"].lower()
    assert report["registration_uncertainty_indicators"]["ba_condition_number"] == 120.5


# ---------------------------------------------------------------------------
# End-to-end Studio API & CLI coverage
# ---------------------------------------------------------------------------

def test_phase6_studio_api_and_cli(tmp_path):
    ws_dir = tmp_path / "ws"
    (ws_dir / "plans").mkdir(parents=True)
    (ws_dir / "scenes" / "hall_scene").mkdir(parents=True)

    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 6
    doc.modelspace().add_lwpolyline([(0, 0), (5, 0), (5, 4), (0, 4), (0, 0)], dxfattribs={"layer": "WALLS"})
    doc.saveas(ws_dir / "plans" / "ground.dxf")
    (ws_dir / "plans" / "lidar_room.plan.json").write_text(json.dumps({
        "walls": [{"start": [0.01, 0.0], "end": [5.01, 0.0]}]
    }))
    (ws_dir / "plans" / "scan.roomplan.json").write_text(json.dumps({
        "walls": [{"start": [0.0, 0.02], "end": [5.0, 0.02]}]
    }))
    (ws_dir / "scenes" / "hall_scene" / "scene.json").write_text(json.dumps({
        "mesh": {"vertices": [[0.0, 0.0, 0.0], [5.0, 0.0, 4.0]]}
    }))

    client = TestClient(create_app(ws_dir))
    headers = {"Origin": "http://127.0.0.1:8765"}

    r_reg = client.post(
        "/api/cad/register",
        headers=headers,
        json={
            "plan_name": "ground.dxf",
            "controls": [
                {"id": "c1", "cad": [0, 0], "scan": [0, 0, 0]},
                {"id": "c2", "cad": [5, 0], "scan": [5, 0, 0]},
                {"id": "c3", "cad": [0, 4], "scan": [0, 0, 4]},
            ],
            "checkpoints": [{"id": "chk", "cad": [5, 4], "scan": [5.01, 0, 4.0]}],
        },
    )
    assert r_reg.status_code == 200
    reg_body = r_reg.json()
    assert reg_body["within_threshold"] is True
    assert reg_body["scale_m_per_cad_unit"] == pytest.approx(1.0, abs=1e-9)

    r_cmp = client.post(
        "/api/cad/compare",
        headers=headers,
        json={
            "plan_name": "ground.dxf",
            "lidar_floorplan_stem": "lidar_room",
            "roomplan_name": "scan.roomplan.json",
            "scene_name": "hall_scene",
        },
    )
    assert r_cmp.status_code == 200
    cmp_body = r_cmp.json()
    assert all(len(v["polylines"]) >= 1 for v in cmp_body["layers"].values())

    r_add = client.post(
        "/api/validation/measurements",
        headers=headers,
        json={"type": "laser_distance", "label": "span_1", "measured_distance_m": 5.0, "reconstructed_value_m": 5.004},
    )
    assert r_add.status_code == 200
    item_id = r_add.json()["id"]

    r_rep = client.post("/api/validation/report", headers=headers, json={"cad_registration": reg_body})
    assert r_rep.status_code == 200
    rep_body = r_rep.json()
    assert rep_body["independent_accuracy"]["count"] == 1
    assert rep_body["independent_accuracy"]["rmse_m"] == pytest.approx(0.004, abs=1e-5)

    r_del = client.delete(f"/api/validation/measurements/{item_id}", headers=headers)
    assert r_del.status_code == 200
    assert client.get("/api/validation/measurements").json() == []

    # Verify CLI `validate` subcommand
    meas_file = tmp_path / "meas.json"
    meas_file.write_text(json.dumps([
        {"type": "scale_bar", "label": "sb", "reference_length_m": 1.0, "reconstructed_value_m": 1.003}
    ]))
    proc = subprocess.run(
        [sys.executable, "-m", "scanmerge3d", "validate", str(meas_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["independent_accuracy"]["count"] == 1
    assert cli_rep["independent_accuracy"]["rmse_m"] == pytest.approx(0.003, abs=1e-5)
