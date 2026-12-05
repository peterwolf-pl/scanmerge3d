import json
import cv2
import numpy as np
import pytest
from scanmerge3d.calibration import (
    distort_pixels,
    load_calibration,
    save_calibration,
    undistort_pixels,
)
from scanmerge3d.capture import extract, projection
from scanmerge3d.markers import dictionary


def test_calibration_profile_roundtrip_and_scale_guard(tmp_path):
    cap = tmp_path / "scan.scanmerge"
    cap.mkdir()
    assert load_calibration(cap) is None
    T_rd = np.eye(4)
    T_rd[:3, 3] = [0.012, -0.004, 0.002]
    save_calibration(cap, [-0.18, 0.04, 0.001, -0.001], T_rgb_depth=T_rd, device_model="iPhone16,2")
    loaded = load_calibration(cap)
    assert loaded is not None
    assert loaded["distortion"] == [-0.18, 0.04, 0.001, -0.001, 0.0]
    assert np.allclose(loaded["T_rgb_depth"], T_rd)
    assert loaded["depth_scale"] == 1.0

    # Reject non-unit LiDAR depth scaling per AGENTS.md metric policy.
    (cap / "calibration" / "profile.json").write_text(json.dumps({
        "schema_version": 1, "distortion": [0, 0, 0, 0], "depth_scale": 1.05,
    }))
    with pytest.raises(ValueError, match="rescale"):
        load_calibration(cap)


def test_distort_and_undistort_pixels_roundtrip():
    K = np.array([[220.0, 0.0, 127.5], [0.0, 220.0, 95.5], [0.0, 0.0, 1.0]])
    dist = [-0.20, 0.06, 0.002, -0.001, 0.0]
    pts = np.array([[40.0, 30.0], [180.0, 50.0], [210.0, 150.0], [70.0, 160.0]])
    warped = distort_pixels(pts, K, dist)
    assert np.max(np.linalg.norm(warped - pts, axis=1)) > 2.0
    recovered = undistort_pixels(warped, K, dist)
    assert np.allclose(recovered, pts, atol=0.05)


def test_extract_corrects_lens_distortion(tmp_path):
    cap = tmp_path / "distorted.scanmerge"
    seg = cap / "segment_000000"
    K = np.array([[240.0, 0.0, 127.5], [0.0, 240.0, 95.5], [0.0, 0.0, 1.0]])
    dist = [-0.25, 0.08, 0.0, 0.0, 0.0]
    tag_img = cv2.aruco.generateImageMarker(dictionary(), 7, 160)
    src_pts = np.array([[0, 0], [160, 0], [160, 160], [0, 160]], dtype=np.float32)
    tag_world = np.array([
        [-0.12, 0.12, -0.75],
        [0.12, 0.12, -0.75],
        [0.12, -0.12, -0.75],
        [-0.12, -0.12, -0.75],
    ])
    poses = [(-0.22, 0.08), (0.0, -0.06), (0.24, 0.05), (-0.1, -0.1)]
    for i, (tx, ty) in enumerate(poses):
        f = seg / f"frame_{i:08d}"
        f.mkdir(parents=True)
        T = np.eye(4)
        T[0, 3] = tx
        T[1, 3] = ty
        P = projection(K, T)
        q = (P @ np.c_[tag_world, np.ones(4)].T).T
        dst_pts = (q[:, :2] / q[:, 2:]).astype(np.float32)
        ideal_img = np.full((192, 256), 255, dtype=np.uint8)
        H, _ = cv2.findHomography(src_pts, dst_pts)
        cv2.warpPerspective(tag_img, H, (256, 192), flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_TRANSPARENT, dst=ideal_img)
        # Apply forward lens distortion onto ideal_img via inverse remap (undistortPixels maps raw -> ideal).
        yy, xx = np.mgrid[0:192, 0:256].astype(np.float32)
        map_ideal = undistort_pixels(np.column_stack([xx.ravel(), yy.ravel()]), K, dist).reshape(192, 256, 2).astype(np.float32)
        raw_img = cv2.remap(ideal_img, map_ideal[:, :, 0], map_ideal[:, :, 1],
                            interpolation=cv2.INTER_LINEAR, borderValue=255)
        cv2.imwrite(str(f / "rgb.jpg"), cv2.cvtColor(raw_img, cv2.COLOR_GRAY2BGR))
        (f / "frame.json").write_text(json.dumps({
            "index": i, "timestamp_s": float(i + 1), "rgb_width": 256, "rgb_height": 192,
            "intrinsics": K.tolist(), "T_arkit_camera": T.tolist(),
        }))
    (cap / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "session_id": "aaaa1111-1111-1111-1111-111111111111",
        "state": "complete", "frame_count": len(poses),
    }))
    reg = {"family": "tag36h11", "markers": [{"tag_id": 7, "measured_size_m": 0.24}]}

    # With heavy radial distortion but NO calibration profile, corners suffer severe >3 cm depth error.
    raw_res = extract(cap, reg)
    raw_err = float(np.max(np.abs(np.asarray(raw_res["corners"]["7"]) - tag_world))) if "7" in raw_res["corners"] else np.inf
    assert raw_err > 0.03

    # After saving calibration profile inside .scanmerge/calibration/profile.json, extraction recovers true corners!
    save_calibration(cap, dist, device_model="synthetic")
    cal_res = extract(cap, reg)
    assert "7" in cal_res["corners"]
    cal_err = float(np.max(np.abs(np.asarray(cal_res["corners"]["7"]) - tag_world)))
    assert cal_err < 0.012 and cal_err < raw_err * 0.25
