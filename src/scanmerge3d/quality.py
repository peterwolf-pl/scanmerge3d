"""Read-only preflight of committed capture metadata, not geometric validation."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from .layout import frame_directories


def inspect_capture(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    frames = frame_directories(root, manifest)
    counts, modes = Counter(), Counter()
    quality_frames = depth_frames = detection_frames = low_detail = fast = gaps = 0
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
        q = meta.get("quality")
        if q is not None:
            values = [float(q[k]) for k in ("sharpness","speed_m_s","angular_speed_deg_s")]
            if not all(math.isfinite(x) and x >= 0 for x in values):
                raise ValueError(f"Invalid quality metadata: {folder.name}")
            quality_frames += 1
            modes[str(q.get("mode","unknown"))] += 1
            low_detail += values[0] < 12
            fast += values[1] > .65 or values[2] > 60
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
    repeated = sorted(i for i,n in counts.items() if n >= 3)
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
    return {"session_id":manifest["session_id"],"state":manifest.get("state"),
            "frames":len(frames),"duration_s":0. if first is None else last-first,
            "gap_count_over_2_5_s":gaps,"longest_gap_s":longest_gap,
            "depth_descriptor_frames":depth_frames,"native_detection_frames":detection_frames,
            "quality_frames":quality_frames,"capture_modes":dict(modes),
            "low_detail_saved_frames":low_detail,"fast_motion_saved_frames":fast,
            "tag_frame_counts":dict(sorted(counts.items())),"tags_seen_at_least_three_times":repeated,
            "warnings":warnings,"geometry_validated":False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_capture(args.capture),indent=2,allow_nan=False))

if __name__ == "__main__":
    main()
