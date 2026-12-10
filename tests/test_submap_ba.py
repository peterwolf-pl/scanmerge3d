import json
import cv2
import numpy as np
from scanmerge3d.capture import projection
from scanmerge3d.markers import dictionary
from scanmerge3d.submap_ba import optimize_submaps, partition_submaps
from scanmerge3d.tiles import index_frames


def test_submap_ba_removes_arkit_vio_drift(tmp_path):
    cap = tmp_path / "drift.scanmerge"
    K = np.array([[220.0, 0.0, 127.5], [0.0, 220.0, 95.5], [0.0, 0.0, 1.0]])
    tag_img = cv2.aruco.generateImageMarker(dictionary(), 3, 140)
    src_pts = np.array([[0, 0], [140, 0], [140, 140], [0, 140]], dtype=np.float32)
    tag_world = np.array([
        [-0.12, 0.12, -1.2],
        [0.12, 0.12, -1.2],
        [0.12, -0.12, -1.2],
        [-0.12, -0.12, -1.2],
    ])
    # Depth buffer depicts a room corner (z = -1.2 wall + x = -0.35 side wall in world frame)
    # Build 3 contiguous submaps (6 frames each, frames_per_submap=6), with progressive VIO drift
    # added to recorded poses while true camera motion visits the scene cleanly.
    drifts = [
        (0.0, 0.0, 0.0),      # submap 0: anchored reference
        (0.025, 0.015, 0.8),  # submap 1: +2.5cm X, +1.5cm Z, +0.8 deg yaw
        (0.050, 0.025, 1.5),  # submap 2: +5.0cm X, +2.5cm Z, +1.5 deg yaw
    ]
    xs_cam = np.linspace(-0.20, 0.25, 18)
    ys_cam = np.array([0.0, 0.08, -0.08] * 6)
    idx_global = 0
    for sm_i, (dx_d, dz_d, dyaw_d) in enumerate(drifts):
        seg = cap / f"segment_{sm_i:06d}"
        ang = np.radians(dyaw_d)
        R_err = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
        T_err = np.eye(4)
        T_err[:3, :3] = R_err
        T_err[0, 3] = dx_d
        T_err[2, 3] = dz_d
        for local_i in range(6):
            f = seg / f"frame_{idx_global:08d}"
            f.mkdir(parents=True)
            T_true = np.eye(4)
            T_true[0, 3] = float(xs_cam[idx_global])
            T_true[1, 3] = float(ys_cam[idx_global])
            T_true[2, 3] = 0.05 * (idx_global % 3)
            # Recorded ARKit pose is T_true polluted by VIO drift (inv(T_err) @ T_true so M_corr recovers T_err)
            T_recorded = np.linalg.inv(T_err) @ T_true

            P_true = projection(K, T_true)
            q = (P_true @ np.c_[tag_world, np.ones(4)].T).T
            dst_pts = (q[:, :2] / q[:, 2:]).astype(np.float32)
            canvas = np.full((192, 256, 3), 240, dtype=np.uint8)
            H, _ = cv2.findHomography(src_pts, dst_pts)
            cv2.warpPerspective(cv2.cvtColor(tag_img, cv2.COLOR_GRAY2BGR), H, (256, 192),
                                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_TRANSPARENT, dst=canvas)
            cv2.imwrite(str(f / "rgb.jpg"), canvas)

            # Raycast true corner walls into 64x48 depth map matching T_true: z_w = -1.2 and x_w = -0.35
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
            depth = d_hit.reshape(48, 64).astype("<f4")
            depth.tofile(f / "depth.f32le")
            np.full((48, 64), 2, dtype=np.uint8).tofile(f / "confidence.u8")

            (f / "frame.json").write_text(json.dumps({
                "index": idx_global, "timestamp_s": float(idx_global + 1),
                "rgb_width": 256, "rgb_height": 192, "intrinsics": K.tolist(),
                "T_arkit_camera": T_recorded.tolist(),
                "depth": {"file": "depth.f32le", "width": 64, "height": 48, "bytes_per_pixel": 4},
                "confidence": {"file": "confidence.u8", "width": 64, "height": 48, "bytes_per_pixel": 1},
            }))
            (f / "apriltags.json").write_text(json.dumps({
                "schema_version": 1, "family": "tag36h11", "image_width": 256, "image_height": 192,
                "detections": [{"id": 3, "corners_px": dst_pts.tolist()}],
            }))
            idx_global += 1

    (cap / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "session_id": "33333333-3333-3333-3333-333333333333",
        "state": "complete", "frame_count": idx_global,
    }))

    sms = partition_submaps(cap, frames_per_submap=6)
    assert len(sms) == 3

    reg = {"family": "tag36h11", "markers": [{"tag_id": 3, "measured_size_m": 0.24}]}
    res = optimize_submaps({"drift.scanmerge": cap}, {"drift.scanmerge": np.eye(4)}, reg, "drift.scanmerge", frames_per_submap=6)
    m = res["metrics"]
    assert m["converged"]
    assert m["overlap_pairs"] >= 1
    assert m["initial_icp_rmse_m"] > 0.012
    assert m["final_icp_rmse_m"] < 0.002
    assert m["final_reproj_rmse_px"] < 0.1

    # Verify index_frames picks up submap_corrections seamlessly and restores drifted poses toward truth.
    net = {
        "ready_for_export": True,
        "reference": "drift.scanmerge",
        "T_reference_session": {"drift.scanmerge": np.eye(4).tolist()},
        "submap_corrections": res["submap_corrections"],
    }
    frames, _ = index_frames([cap], net, 1)
    T_last_corrected = frames[-1][3]
    err_pos = np.linalg.norm(T_last_corrected[:3, 3] - np.array([float(xs_cam[-1]), float(ys_cam[-1]), 0.05 * ((idx_global - 1) % 3)]))
    assert err_pos < 0.008
    assert m["unsupported_submaps"] == []
