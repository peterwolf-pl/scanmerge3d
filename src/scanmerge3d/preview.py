"""Bounded deterministic sampling of ScanMerge's own binary PLY exports and captures."""
import json
from pathlib import Path
import cv2
import numpy as np
from .capture import projection
from .layout import frame_directories
from .pointcloud import VERTEX, _raster, backproject

PROPERTIES = [b"property float x", b"property float y", b"property float z",
              b"property uchar red",b"property uchar green",b"property uchar blue"]

def ply_layout(path):
    """Return the payload offset and vertex count of our exact binary layout."""
    path = Path(path)
    with path.open("rb") as f:
        lines=[]
        for _ in range(32):
            line=f.readline(512).strip()
            if not line: raise ValueError("Invalid PLY header")
            lines.append(line)
            if line==b"end_header": break
        offset=f.tell()
    if lines[:2]!=[b"ply",b"format binary_little_endian 1.0"] or lines[-1]!=b"end_header":
        raise ValueError("Unsupported PLY encoding")
    elements=[l for l in lines if l.startswith(b"element ")]
    if len(elements)!=1 or not elements[0].startswith(b"element vertex "):
        raise ValueError("Expected vertex-only PLY")
    if [l for l in lines if l.startswith(b"property ")]!=PROPERTIES:
        raise ValueError("Unexpected PLY vertex layout")
    count=int(elements[0].split()[-1])
    if count<0 or path.stat().st_size!=offset+count*VERTEX.itemsize:
        raise ValueError("Invalid PLY vertex count")
    return offset, count


def sample_ply(path, limit=100000):
    if not 1<=limit<=100000:
        raise ValueError("Preview limit must be 1..100000")
    offset, count = ply_layout(path)
    if count==0: return b""
    mapped=np.memmap(path,mode="r",dtype=VERTEX,offset=offset,shape=(count,))
    try:
        # Evenly spaced indices, no full point cloud materialized.
        indices=np.arange(min(count,limit),dtype=np.int64)*count//min(count,limit)
        return mapped[indices].tobytes()
    finally:
        del mapped


def sample_capture_vertices(root, limit=100000, min_confidence=2, alignment=None, max_frames=48):
    if not 1 <= limit <= 100000:
        raise ValueError("Preview limit must be 1..100000")
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported capture schema")
    A = np.eye(4) if alignment is None else np.asarray(alignment, float)
    projection(np.eye(3), A)
    frames = frame_directories(root, manifest)
    if len(frames) > max_frames:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, max_frames, dtype=int)]
    stride = 4 if len(frames) > 12 else 2
    chunks = []
    for folder in frames:
        meta = json.loads((folder / "frame.json").read_text())
        if not meta.get("depth") or not meta.get("confidence"):
            continue
        depth = _raster(folder, meta["depth"], "<f4", "depth.f32le")
        confidence = _raster(folder, meta["confidence"], "u1", "confidence.u8")
        bgr = cv2.imread(str(folder / "rgb.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None or bgr.shape[:2] != (meta["rgb_height"], meta["rgb_width"]):
            raise ValueError(f"Image/calibration mismatch in {folder.name}")
        pts = backproject(depth, confidence, bgr[:, :, ::-1], meta["intrinsics"],
                          A @ np.asarray(meta["T_arkit_camera"], float),
                          stride=stride, min_confidence=min_confidence)
        if len(pts):
            chunks.append(pts)
    if not chunks:
        raise ValueError("No valid depth points; RGB-only sessions require photogrammetry")
    merged = np.concatenate(chunks)
    if len(merged) > limit:
        idx = np.arange(limit, dtype=np.int64) * len(merged) // limit
        merged = merged[idx]
    return merged


def sample_capture(root, limit=100000, min_confidence=2, alignment=None):
    return sample_capture_vertices(root, limit=limit, min_confidence=min_confidence, alignment=alignment).tobytes()


def estimate_bounds(captures, alignments=None, margin_m=0.25):
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for cap in captures:
        cap = Path(cap)
        A = None if not alignments else alignments.get(cap.name)
        v = sample_capture_vertices(cap, limit=25000, min_confidence=2, alignment=A, max_frames=24)
        xyz = np.column_stack([v["x"], v["y"], v["z"]])
        # Use robust percentiles slightly padded so isolated noise spikes do not inflate bounds.
        lo = np.minimum(lo, np.percentile(xyz, 0.5, axis=0))
        hi = np.maximum(hi, np.percentile(xyz, 99.5, axis=0))
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValueError("Unable to estimate bounds from captures")
    return [float(x) for x in np.r_[lo - margin_m, hi + margin_m]]
