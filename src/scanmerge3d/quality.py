"""Read-only preflight of committed capture metadata, not geometric validation."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from .capture_settings import validate_capture_settings
from .layout import frame_directories


def inspect_capture(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    frames = frame_directories(root, manifest)
    effective_cfg = None
    if manifest.get("capture_settings") is not None:
        effective_cfg = validate_capture_settings(manifest["capture_settings"])
    sharp_floor = effective_cfg["minimum_sharpness"] if effective_cfg else 12.0
    max_speed = effective_cfg["maximum_speed_m_s"] if effective_cfg else 0.65
    max_angular = effective_cfg["maximum_angular_speed_deg_s"] if effective_cfg else 60.0
    counts, modes = Counter(), Counter()
    quality_frames = depth_frames = smoothed_depth_frames = detection_frames = low_detail = fast = gaps = exposure_warnings = 0
    previous = first = last = None
    longest_gap = 0.
    warnings = []
    for folder in frames:
        meta = json.loads((folder / "frame.json").read_text())
        ts = float(meta["timestamp_s"])
        if not math.isfinite(ts) or (previous is not None and ts <= previous):
            raise ValueError(f"Invalid frame timestamp: {folder.name}")
        if previous is not None:
            gap = ts - previous
            longest_gap = max(longest_gap, gap)
            gaps += gap > 2.5
        if first is None:
            first = ts
        previous = last = ts
        depth_frames += bool(meta.get("depth") and meta.get("confidence"))
        smoothed_depth_frames += bool(meta.get("smoothed_depth") and meta.get("smoothed_confidence"))
        q = meta.get("quality")
        if q is not None:
            values = [float(q[k]) for k in ("sharpness","speed_m_s","angular_speed_deg_s")]
            if not all(math.isfinite(x) and x >= 0 for x in values):
                raise ValueError(f"Invalid quality metadata: {folder.name}")
            quality_frames += 1
            modes[str(q.get("mode","unknown"))] += 1
            low_detail += values[0] < sharp_floor
            fast += values[1] > max_speed or values[2] > max_angular
            ev = q.get("exposure_offset_ev")
            if ev is not None and (not math.isfinite(float(ev)) or abs(float(ev)) > 1.5):
                exposure_warnings += 1
        tags = folder / "apriltags.json"
        if tags.is_file():
            obs = json.loads(tags.read_text())
            if obs.get("family") != "tag36h11":
                raise ValueError(f"Unexpected marker family: {folder.name}")
            detection_frames += 1
            ids = [d["id"] for d in obs["detections"]]
            if any(type(i) is not int or not 0 <= i <= 586 for i in ids):
                raise ValueError(f"Invalid marker ID: {folder.name}")
            # Duplicate ID detections in a frame are ambiguous; ignore that ID.
            counts.update(i for i,n in Counter(ids).items() if n == 1)
    min_obs = 3
    repeated = sorted(i for i,n in counts.items() if n >= min_obs)
    if manifest.get("state") != "complete":
        warnings.append("Capture not finalized")
    if len(repeated) < 3:
        warnings.append("Fewer than three tags observed in three distinct saved frames")
    if detection_frames < len(frames):
        warnings.append("Native observations missing for some frames; run Mac detector")
    if gaps:
        warnings.append("Long gaps between saved frames; inspect spatial continuity")
    if quality_frames < len(frames):
        warnings.append("Quality metadata unavailable for some frames")
    if manifest.get("lidar_enabled") and depth_frames < len(frames):
        warnings.append("Some frames have no depth/confidence descriptors")
    if exposure_warnings:
        warnings.append(f"Exposure offset > 1.5 EV in {exposure_warnings} frame(s)")
    report = {
        "session_id": manifest["session_id"],
        "state": manifest.get("state"),
        "frames": len(frames),
        "duration_s": 0. if first is None else last - first,
        "gap_count_over_2_5_s": gaps,
        "longest_gap_s": longest_gap,
        "depth_descriptor_frames": depth_frames,
        "smoothed_depth_descriptor_frames": smoothed_depth_frames,
        "native_detection_frames": detection_frames,
        "quality_frames": quality_frames,
        "capture_modes": dict(modes),
        "low_detail_saved_frames": low_detail,
        "fast_motion_saved_frames": fast,
        "exposure_warning_frames": exposure_warnings,
        "tag_frame_counts": dict(sorted(counts.items())),
        "tags_seen_at_least_three_times": repeated,
        "warnings": warnings,
        "geometry_validated": False,
    }
    if effective_cfg is not None:
        report["effective_configuration"] = effective_cfg
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_capture(args.capture),indent=2,allow_nan=False))

if __name__ == "__main__":
    main()
