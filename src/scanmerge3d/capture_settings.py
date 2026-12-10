"""Versioned Phase 2 capture profile presets and manifest configuration validation."""
from __future__ import annotations

import math

SCHEMA_VERSION = 1
VALID_ATLAS_SIZES = (512, 1024, 2048, 4096)

DEFAULT_CAPTURE_PROFILES: dict[str, dict] = {
    "building": {
        "preset": "building",
        "minimum_frame_interval_ms": 500.0,
        "translation_threshold_mm": 100.0,
        "rotation_threshold_deg": 10.0,
        "maximum_speed_m_s": 0.60,
        "maximum_angular_speed_deg_s": 45.0,
        "stationary_refresh_s": 2.0,
        "voxel_mm": 40.0,
        "atlas_size": 1024,
        "frame_step": 3,
    },
    "room": {
        "preset": "room",
        "minimum_frame_interval_ms": 250.0,
        "translation_threshold_mm": 40.0,
        "rotation_threshold_deg": 5.0,
        "maximum_speed_m_s": 0.35,
        "maximum_angular_speed_deg_s": 30.0,
        "stationary_refresh_s": 1.5,
        "voxel_mm": 20.0,
        "atlas_size": 2048,
        "frame_step": 1,
    },
    "machine": {
        "preset": "machine",
        "minimum_frame_interval_ms": 250.0,
        "translation_threshold_mm": 25.0,
        "rotation_threshold_deg": 3.0,
        "maximum_speed_m_s": 0.15,
        "maximum_angular_speed_deg_s": 20.0,
        "stationary_refresh_s": 1.0,
        "voxel_mm": 10.0,
        "atlas_size": 2048,
        "frame_step": 1,
    },
    "detail": {
        "preset": "detail",
        "minimum_frame_interval_ms": 250.0,
        "translation_threshold_mm": 15.0,
        "rotation_threshold_deg": 2.0,
        "maximum_speed_m_s": 0.10,
        "maximum_angular_speed_deg_s": 15.0,
        "stationary_refresh_s": 1.0,
        "voxel_mm": 5.0,
        "atlas_size": 4096,
        "frame_step": 1,
        "accuracy_notice": "LiDAR detail mode configures tighter sampling/voxel defaults; it does not claim sub-sensor accuracy.",
    },
    "custom": {
        "preset": "custom",
        "minimum_frame_interval_ms": 250.0,
        "translation_threshold_mm": 40.0,
        "rotation_threshold_deg": 5.0,
        "maximum_speed_m_s": 0.35,
        "maximum_angular_speed_deg_s": 30.0,
        "stationary_refresh_s": 1.5,
        "voxel_mm": 20.0,
        "atlas_size": 2048,
        "frame_step": 1,
    },
}


def _check_num(mapping: dict, key: str, lo: float, hi: float) -> float:
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not lo <= float(val) <= hi:
        raise ValueError(f"Invalid capture setting {key}: expected value in [{lo}, {hi}]")
    return float(val)


def validate_capture_settings(data: dict) -> dict:
    """Validate an iOS CaptureSettings dictionary stored in manifest.json."""
    if not isinstance(data, dict):
        raise ValueError("capture_settings must be an object")
    if data.get("schemaVersion") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported capture_settings schemaVersion: {data.get('schemaVersion')}")
    preset = str(data.get("preset", ""))
    if preset not in DEFAULT_CAPTURE_PROFILES:
        raise ValueError(f"Unknown capture_settings preset: {preset!r}")
    name = str(data.get("profileName", "")).strip()
    if not name:
        raise ValueError("capture_settings profileName must not be empty")

    cam = data["camera"]
    _check_num(cam, "jpegCompressionQuality", 0.50, 1.0)
    min_sharp = _check_num(cam, "minimumImageSharpness", 0.5, 100.0)
    _check_num(cam, "minimumFrameIntervalMs", 50.0, 5000.0)
    _check_num(cam, "translationThresholdMm", 5.0, 500.0)
    _check_num(cam, "rotationThresholdDeg", 0.5, 45.0)
    max_speed = _check_num(cam, "maximumSpeedMps", 0.05, 2.5)
    max_ang = _check_num(cam, "maximumAngularSpeedDegPerSec", 5.0, 180.0)
    _check_num(cam, "stationaryFrameIntervalSec", 0.25, 10.0)
    _check_num(cam, "maximumCaptureFrameRateHz", 1.0, 30.0)

    lidar = data["lidar"]
    conf = lidar["minimumConfidence"]
    if type(conf) is not int or conf not in (0, 1, 2):
        raise ValueError("Invalid lidar.minimumConfidence")
    d_min = _check_num(lidar, "minimumDepthM", 0.10, 2.0)
    d_max = _check_num(lidar, "maximumDepthM", 0.50, 8.0)
    if d_min >= d_max:
        raise ValueError("lidar.minimumDepthM must be < lidar.maximumDepthM")
    if not (lidar.get("recordRawDepth") or lidar.get("recordSmoothedDepth")):
        raise ValueError("At least one depth variant must be enabled")

    mgmt = data["management"]
    _check_num(mgmt, "maximumSegmentDurationSec", 10.0, 600.0)
    if type(mgmt.get("maximumFramesPerSegment")) is not int or not 10 <= mgmt["maximumFramesPerSegment"] <= 2000:
        raise ValueError("Invalid management.maximumFramesPerSegment")
    if mgmt.get("independentSessionDurationLimitSec") is not None:
        _check_num(mgmt, "independentSessionDurationLimitSec", 30.0, 3600.0)
    if type(mgmt.get("minimumAvailableStorageMiB")) is not int or not 128 <= mgmt["minimumAvailableStorageMiB"] <= 16384:
        raise ValueError("Invalid management.minimumAvailableStorageMiB")

    rec = data["reconstruction"]
    voxel_mm = _check_num(rec, "voxelSizeMm", 3.0, 100.0)
    atlas = rec.get("textureAtlasSize")
    if type(atlas) is not int or atlas not in VALID_ATLAS_SIZES:
        raise ValueError("Invalid reconstruction.textureAtlasSize")
    step = rec.get("frameStep")
    if type(step) is not int or not 1 <= step <= 10:
        raise ValueError("Invalid reconstruction.frameStep")

    return {
        "schema_version": SCHEMA_VERSION,
        "preset": preset,
        "profile_name": name,
        "sampling_mode": str(data.get("samplingMode", "adaptive")),
        "minimum_sharpness": min_sharp,
        "maximum_speed_m_s": max_speed,
        "maximum_angular_speed_deg_s": max_ang,
        "voxel_mm": voxel_mm,
        "atlas_size": atlas,
        "frame_step": step,
        "record_raw_depth": bool(lidar.get("recordRawDepth")),
        "record_smoothed_depth": bool(lidar.get("recordSmoothedDepth")),
    }
