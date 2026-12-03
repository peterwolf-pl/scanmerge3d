"""Versioned capture directory discovery; never mix independent session roots."""
import re
from pathlib import Path

FRAME = re.compile(r"frame_(\d{8})")
SEGMENT = re.compile(r"segment_(\d{6})")

def frame_directories(root, manifest):
    root = Path(root)
    version = manifest.get("schema_version")
    if version not in (1, 2):
        raise ValueError("Unsupported capture schema")
    direct = [p for p in root.iterdir() if p.is_dir() and FRAME.fullmatch(p.name)]
    segments = sorted(p for p in root.iterdir() if p.is_dir() and SEGMENT.fullmatch(p.name))
    if (version == 1 and segments) or (version == 2 and direct):
        raise ValueError("Mixed capture layouts")
    frames = direct if version == 1 else [
        p for s in segments for p in s.iterdir() if p.is_dir() and FRAME.fullmatch(p.name)]
    if any(p.is_symlink() or p.parent.is_symlink() for p in frames):
        raise ValueError("Symlinked capture frame")
    frames.sort(key=lambda p: p.name)
    indices = [int(FRAME.fullmatch(p.name)[1]) for p in frames]
    if indices != list(range(len(indices))):
        raise ValueError("Missing or duplicate committed frame indices")
    if manifest.get("state") == "complete" and manifest.get("frame_count") != len(frames):
        raise ValueError("Completed manifest frame count mismatch")
    return frames
