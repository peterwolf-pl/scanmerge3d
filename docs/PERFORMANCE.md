# ScanMerge3D Synthetic Performance & Scaling Report (Phase 12)

> **Scope & Epistemic Boundary:** Measurements below are reproducible **synthetic scaling benchmarks** executed locally via `python -m scanmerge3d benchmark`. They characterize compute throughput, O(N) runtime linearity, and bounded process memory (`tracemalloc` peak Python heap + OS `ru_maxrss`). **They do NOT measure Metal GPU driver memory directly and do NOT establish physical museum measurement accuracy.** Physical accuracy and mobile thermal endurance require the two-room field protocol ([field_validation.py](../src/scanmerge3d/field_validation.py)).

## Reproducible Multi-Scale Benchmark (`100` to `10,000` frames)

Command:

```bash
python -m scanmerge3d benchmark --scales 100 1000 5000 10000 --output benchmark.json
```

Observed environment (`2026-12-08`):
- **Platform / Arch:** `darwin` / `arm64` (Apple Silicon, `8` logical CPUs)
- **Python / NumPy:** Python `3.12.16`, NumPy `2.5.5`
- **Workload:** Synthetic calibrated depth (`24x32`, `voxel=0.05 m`, `block_size=8`) streamed through `rigid_fit` (every 50 frames) and `SparseVolume.integrate`.

| Frames | Wall Time (s) | Throughput (fps) | Active Sparse Blocks | Sparse Block Memory (B) | Python Peak Heap (B) | Process Peak RSS (B) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 1.6107 | 62.1 | 51 | 208,896 | 606,809 | 133,398,528 |
| 1,000 | 9.2178 | 108.5 | 87 | 356,352 | 834,451 | 134,070,272 |
| 5,000 | 46.1429 | 108.4 | 90 | 368,640 | 696,895 | 134,152,192 |
| 10,000 | 94.7152 | 105.6 | 90 | 368,640 | 696,283 | 134,152,192 |

Key scaling observations:
- **Linear time scaling:** Throughput stabilizes at ~`105.6–108.5 fps` from `1,000` through `10,000` frames cleanly with zero quadratic blowup.
- **Bounded memory (`100` -> `10,000` frames):** Main-process RSS stays flat within `~0.75 MB` (`133.40 MB` -> `134.15 MB`) and sparse allocation converges to `90` active `8^3` voxel blocks (`368,640` bytes).
- **Streaming & Validated Multi-Format Export (`benchmark_streaming_and_exports`):**
  - `SpatialSceneStreamer` (`AABBTree` frustum + SSE LOD selection over `128` indexed tiles, `30` camera steps): `0.067 s`.
  - Validated export + independent reader verification of `9` archival/viz formats (`glb`, `ply`, `obj`, `stl`, `las`, `e57`, `ogc_3dtiles`, `dxf_section`, `ifc`): `0.0158 s`.

## Historical M2 Baseline Worker Measurements (Phase 1.1)

From M2 MacBook Air (16 GiB, macOS `arm64`, 100 synthetic `256x192` frames on `ScanMergeMetalTSDF`):
- **Unbounded baseline worker RSS** (`1 / 50 / 100` registrations): `12,512 / 37,888 / 63,728` KiB (wall `0.0494 s`).
- **`Custom 4 MiB` bounded LRU worker RSS**: `12,608 / 16,320 / 16,320` KiB (`84` evictions, `peak_frames = 16`, `peak_resource_bytes = 4,046,848 <= 4,194,304`, wall `0.0819 s`).
- **`Automatic` policy worker RSS**: `12,576 / 24,480 / 36,560` KiB (wall `0.0782 s`).
