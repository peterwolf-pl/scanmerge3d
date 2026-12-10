"""Phase 2 regression tests for capture settings, manifest persistence, quality, and transfer."""
import hashlib
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from scanmerge3d.capture_settings import DEFAULT_CAPTURE_PROFILES, validate_capture_settings
from scanmerge3d.quality import inspect_capture
from scanmerge3d.studio import create_app
from scanmerge3d.transfer import create_app as create_transfer_app


def _sample_capture_settings(preset="machine"):
    p = DEFAULT_CAPTURE_PROFILES[preset]
    return {
        "schemaVersion": 1,
        "profileID": "00000000-0000-0000-0000-000000000003",
        "profileName": preset.capitalize(),
        "preset": preset,
        "samplingMode": "adaptive",
        "camera": {
            "jpegCompressionQuality": 0.98,
            "rgbRecordingQuality": "high",
            "minimumImageSharpness": 5.0,
            "minimumFrameIntervalMs": p["minimum_frame_interval_ms"],
            "translationThresholdMm": p["translation_threshold_mm"],
            "rotationThresholdDeg": p["rotation_threshold_deg"],
            "maximumSpeedMps": p["maximum_speed_m_s"],
            "maximumAngularSpeedDegPerSec": p["maximum_angular_speed_deg_s"],
            "stationaryFrameIntervalSec": p["stationary_refresh_s"],
            "maximumCaptureFrameRateHz": 15.0,
            "exposureConsistencyDiagnostics": True,
            "motionBlurRejection": True,
            "highResolutionPhotoCapture": True,
        },
        "lidar": {
            "minimumConfidence": 2,
            "minimumDepthM": 0.15,
            "maximumDepthM": 5.0,
            "recordRawDepth": True,
            "recordSmoothedDepth": True,
            "depthDiscontinuityRejection": True,
        },
        "management": {
            "maximumSegmentDurationSec": 120.0,
            "maximumFramesPerSegment": 240,
            "independentSessionDurationLimitSec": 600.0,
            "minimumAvailableStorageMiB": 512,
            "thermalManagementPolicy": "balanced",
            "automaticRecordingSlowdown": True,
            "safeRecordingTermination": True,
            "captureQualityWarnings": True,
        },
        "reconstruction": {
            "voxelSizeMm": p["voxel_mm"],
            "textureAtlasSize": p["atlas_size"],
            "frameStep": p["frame_step"],
        },
        "performance": {
            "level": "balanced",
            "previewOverlayIntervalSec": 0.35,
            "uiPublishIntervalSec": 0.25,
            "guidanceSampleIntervalSec": 0.22,
            "thermalSlowdownMultiplier": 2.0,
        },
        "aprilTag": {
            "detectionQuality": "standard",
            "detectionFrequencyHz": 3.0,
            "minimumDecisionMargin": 20.0,
            "maximumHammingDistance": 0,
            "minimumObservationCount": 3,
            "minimumCameraBaselineM": 0.12,
            "expectedMarkerSizeM": 0.16,
            "automaticMarkerReadiness": True,
        },
    }


def test_default_capture_profiles_match_engineering_table():
    assert set(DEFAULT_CAPTURE_PROFILES) == {"building", "room", "machine", "detail", "custom"}
    b = DEFAULT_CAPTURE_PROFILES["building"]
    assert (b["minimum_frame_interval_ms"], b["translation_threshold_mm"], b["rotation_threshold_deg"]) == (500, 100, 10)
    assert (b["maximum_speed_m_s"], b["maximum_angular_speed_deg_s"], b["stationary_refresh_s"]) == (0.60, 45, 2.0)
    assert (b["voxel_mm"], b["atlas_size"], b["frame_step"]) == (40, 1024, 3)

    d = DEFAULT_CAPTURE_PROFILES["detail"]
    assert (d["minimum_frame_interval_ms"], d["translation_threshold_mm"], d["rotation_threshold_deg"]) == (250, 15, 2)
    assert (d["voxel_mm"], d["atlas_size"], d["frame_step"]) == (5, 4096, 1)
    assert "sub-sensor" in d["accuracy_notice"]


def test_validate_capture_settings_rejects_invalid_values():
    cfg = _sample_capture_settings("room")
    summary = validate_capture_settings(cfg)
    assert summary["preset"] == "room"
    assert summary["voxel_mm"] == 20.0
    assert summary["atlas_size"] == 2048

    bad_schema = {**cfg, "schemaVersion": 99}
    with pytest.raises(ValueError, match="schemaVersion"):
        validate_capture_settings(bad_schema)

    bad_depth = json.loads(json.dumps(cfg))
    bad_depth["lidar"]["minimumDepthM"] = 4.0
    bad_depth["lidar"]["maximumDepthM"] = 2.0
    with pytest.raises(ValueError, match="minimumDepthM"):
        validate_capture_settings(bad_depth)

    bad_variant = json.loads(json.dumps(cfg))
    bad_variant["lidar"]["recordRawDepth"] = False
    bad_variant["lidar"]["recordSmoothedDepth"] = False
    with pytest.raises(ValueError, match="depth variant"):
        validate_capture_settings(bad_variant)

    bad_atlas = json.loads(json.dumps(cfg))
    bad_atlas["reconstruction"]["textureAtlasSize"] = 1234
    with pytest.raises(ValueError, match="textureAtlasSize"):
        validate_capture_settings(bad_atlas)


def test_quality_and_studio_and_transfer_with_phase2_manifest(tmp_path):
    ws = tmp_path / "ws"
    cap = ws / "captures" / "phase2.scanmerge"
    seg = cap / "segment_000000"
    f0 = seg / "frame_00000000"
    f0.mkdir(parents=True)
    cv2.imwrite(str(f0 / "rgb.jpg"), np.full((32, 32, 3), 180, dtype=np.uint8))
    np.ones((16, 16), dtype="<f4").tofile(f0 / "depth.f32le")
    np.full((16, 16), 2, dtype=np.uint8).tofile(f0 / "confidence.u8")
    np.ones((16, 16), dtype="<f4").tofile(f0 / "smoothed_depth.f32le")
    np.full((16, 16), 2, dtype=np.uint8).tofile(f0 / "smoothed_confidence.u8")
    (f0 / "frame.json").write_text(json.dumps({
        "index": 0, "timestamp_s": 1.0, "rgb_width": 32, "rgb_height": 32,
        "intrinsics": [[40, 0, 16], [0, 40, 16], [0, 0, 1]],
        "T_arkit_camera": np.eye(4).tolist(),
        "depth": {"file": "depth.f32le", "width": 16, "height": 16, "bytes_per_pixel": 4},
        "confidence": {"file": "confidence.u8", "width": 16, "height": 16, "bytes_per_pixel": 1},
        "smoothed_depth": {"file": "smoothed_depth.f32le", "width": 16, "height": 16, "bytes_per_pixel": 4},
        "smoothed_confidence": {"file": "smoothed_confidence.u8", "width": 16, "height": 16, "bytes_per_pixel": 1},
        "depth_variant": "raw+smoothed",
        "tracking": "normal",
        "quality": {
            "mode": "adaptive", "sharpness": 8.0, "speed_m_s": 0.12,
            "angular_speed_deg_s": 10.0, "exposure_duration_s": 0.01, "exposure_offset_ev": 1.8,
        },
    }))
    (f0 / "apriltags.json").write_text(json.dumps({
        "schema_version": 1, "family": "tag36h11", "image_width": 32, "image_height": 32,
        "detections": [{"id": 1, "hamming": 0, "decision_margin": 40.0, "center_px": [16, 16], "corners_px": [[10, 10], [22, 10], [22, 22], [10, 22]]}],
    }))
    sid = "44444444-4444-4444-4444-444444444444"
    (cap / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "session_id": sid, "label": "Press 01",
        "lidar_enabled": True, "state": "complete", "frame_count": 1,
        "capture_settings": _sample_capture_settings("machine"),
    }))

    report = inspect_capture(cap)
    assert report["smoothed_depth_descriptor_frames"] == 1
    assert report["exposure_warning_frames"] == 1
    assert report["effective_configuration"]["preset"] == "machine"
    assert report["effective_configuration"]["voxel_mm"] == 10.0

    with TestClient(create_app(ws)) as client:
        scans = client.get("/api/scans").json()
        assert len(scans) == 1
        assert scans[0]["effective_configuration"]["preset"] == "machine"
        q_resp = client.get("/api/scans/phase2.scanmerge/quality").json()
        assert q_resp["effective_configuration"]["atlas_size"] == 2048

    # Transfer server must publish Phase 2 packages containing smoothed depth + capture_settings.
    dst_ws = tmp_path / "receiver_ws"
    token = "t" * 32
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(create_transfer_app(dst_ws, token)) as tclient:
        files = []
        for p in sorted(cap.rglob("*")):
            if p.is_file():
                raw = p.read_bytes()
                files.append({
                    "path": p.relative_to(cap).as_posix(),
                    "size": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                })
        offer = tclient.post("/v1/offer", headers=headers, json={"session_id": sid, "files": files})
        assert offer.status_code == 200, offer.text
        for item in files:
            up = tclient.put(
                f"/v1/session/{sid}/file/{item['path']}",
                headers=headers,
                content=(cap / item["path"]).read_bytes(),
            )
            assert up.status_code == 200, up.text
        pub = tclient.post(f"/v1/session/{sid}/publish", headers=headers)
        assert pub.status_code == 200, pub.text
        assert pub.json()["published"] is True
