"""Combine already registered, metric ScanMerge PLYs without loading them into RAM."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .preview import PROPERTIES, ply_layout, sample_ply


def aggregate_aligned_clouds(clouds, output):
    """Stream vertex payloads verbatim. Existing inputs and outputs are immutable."""
    layouts = [(path, *ply_layout(path)) for path in clouds]
    if len(layouts) < 2 or any(count == 0 for _, _, count in layouts):
        raise ValueError("Every selected capture must contribute points")
    total = sum(count for _, _, count in layouts)
    header = [b"ply", b"format binary_little_endian 1.0",
              b"comment ScanMerge3D aligned aggregation; meters in reference ARKit Y-up frame",
              f"element vertex {total}".encode("ascii"), *PROPERTIES, b"end_header"]
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / output.name
        with staging.open("xb") as destination:
            destination.write(b"\n".join(header) + b"\n")
            for path, offset, _ in layouts:
                with path.open("rb") as source:
                    source.seek(offset)
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
        # Publish only a complete result, without replacing an existing file.
        output.hardlink_to(staging)
    return total


def sample_aligned_clouds(clouds):
    """Take a quota per capture so small captures are not lost in the preview."""
    if not 2 <= len(clouds) <= 100:
        raise ValueError("Expected 2–100 aligned captures")
    quota = 100_000 // len(clouds)
    samples = [sample_ply(path, limit=quota) for path in clouds]
    if any(not sample for sample in samples):
        raise ValueError("Every selected capture must contribute points")
    return b"".join(samples)
