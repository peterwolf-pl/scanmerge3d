"""Bounded deterministic sampling of ScanMerge's own binary PLY exports."""
from pathlib import Path
import numpy as np
from .pointcloud import VERTEX

PROPERTIES = [b"property float x", b"property float y", b"property float z",
              b"property uchar red",b"property uchar green",b"property uchar blue"]

def sample_ply(path, limit=100000):
    if not 1<=limit<=100000:
        raise ValueError("Preview limit must be 1..100000")
    path=Path(path)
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
    if count==0: return b""
    mapped=np.memmap(path,mode="r",dtype=VERTEX,offset=offset,shape=(count,))
    try:
        # Evenly spaced indices, no full point cloud materialized.
        indices=np.arange(min(count,limit),dtype=np.int64)*count//min(count,limit)
        return mapped[indices].tobytes()
    finally:
        del mapped
