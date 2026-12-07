# Museum-scale tiled TSDF (prototype)

Choose the ROI in the common reference session frame (meters, Y up). The engine snaps the upper boundary outward to a common integer lattice and divides the region into nonoverlapping cores with a four-voxel halo. A conservative frustum test skips frames that cannot see the halo. Only one dense TSDF tile is allocated at a time; each tile uses the same global sample coordinates. Triangle centroids assign ownership to one core. This avoids duplicate ownership, but is not yet a welded or guaranteed crack-free surface.

```bash
python -m pip install -e '.[test,studio,fusion]'
python -m scanmerge3d.tiles ~/ScanMergeWorkspace/captures/A.scanmerge --bounds -4 -1 -5 4 3 2 --voxel-mm 20 --tile-cells 96 --output ~/ScanMergeWorkspace/tiles/room-a
```

For multiple captures provide --network pointing to a successful Studio network.json. Bounds are illustrative, not measured. Run the same command again to resume. The config includes a SHA-256 fingerprint of the used depth/confidence inputs, metadata and transforms. Completed tile directories are atomically published and validated by checksums on reuse. A failed or interrupted job does not overwrite completed tiles. Do not edit source captures during processing. A single process lock prevents concurrent runs in the same output directory.

Output: config.json, tile-ID/mesh.ply (if observed), tile-ID/tile.json, and tileset.json after completion. This is a ScanMerge-specific manifest, NOT an OGC 3D Tiles tileset. Empty tiles are recorded rather than fabricated. A 96-cell core at 20 mm covers 1.92 m per axis. The maximum tile count is 10,000, frame index 100,000, and working volume 8 million voxels. All frames are indexed in memory; this is not a sparse out-of-core voxel hash. Actual peak memory includes mesh extraction. No color textures, seam welding, LOD, browser mesh rendering or automatic ROI detection yet. Real device and architectural field validation remain required.

## Metal GPU TSDF and memory management (Phase 1.1)

When `apps/macos-tsdf` is built on Apple Silicon (`bash apps/macos-tsdf/build.sh`), `scanmerge3d.tiles` defaults to `backend="auto"` and negotiates protocol v2 with `scanmerge-metal-tsdf`:

- **Resource-aware budgets & policies:** `MetalSettings(policy, budget_mib, timeout_s)` supports `Automatic`, `Conservative`, `Balanced`, `Performance`, and `Custom` (in `(0, 2048]` MiB). Budgets are bounded by `MTLDevice.recommendedMaxWorkingSetSize`, physical memory, `maxBufferLength`, and runtime macOS VM pressure (`kern.memorystatus_vm_pressure_level`), checked dynamically across tiles and batches.
- **Bounded LRU GPU frame cache & reusable workspace:** Depth (`f32le`) and confidence (`u8`) rasters are packed into one shared `MTLBuffer` per frame and evicted in LRU order before exceeding the negotiated working-set budget. Large view lists (>64 views or exceeding remaining frame budget) split into sequential continuation batches reusing the tile workspace buffer without round-tripping intermediate TSDF grids to CPU.
- **Deadlines, restart & non-mixed CPU fallback:** IPC requests enforce `timeout_s`. On worker crash/timeout/pressure reduction, `tiles` discards the old worker and stale IDs, restarts the worker once, and retries the tile from scratch. Under `backend="auto"`, unrecoverable worker or budget errors fall back cleanly to a fresh CPU TSDF integration for that tile without mixing partial GPU/CPU buffers; explicit `backend="metal"` fails closed. Every `tile.json` and `tileset.json` records backend provenance, `metal_settings`, and `metal_telemetry` (hits, misses, evictions, restarts, fallbacks, peak resource/device bytes).

Status: implemented, Metal worker compiled and synthetically tested on Apple M2; multi-room physical capture benchmarks remain pending.

## GLB catalogue

Export verified tile meshes to independent GLB 2.0 assets:

```bash
python -m scanmerge3d.glb_tiles ~/ScanMergeWorkspace/tiles/room-a ~/ScanMergeWorkspace/scenes/room-a --building MKA --floor Ground --room Workshop
```

Each GLB stores tile-relative vertices and a node translation to the reference frame. The exporter checks the PLY checksum and vertex/face counts and processes tiles individually. The resulting scene.json preserves building/floor/room labels, reference, resolution, bounding boxes and GLB checksums. No full museum mesh is assembled. This is a local catalogue, not OGC 3D Tiles or a streaming scene graph. The exported meshes contain geometry and a neutral material, no captured textures or explicit normals. LOD and real-time visibility selection remain pending.

Five isolated synthetic tests passed on Linux using the new tile and GLB modules and copied required TSDF, calibration and raster routines: tile ownership, frustum rejection, four-tile surface and resume/checksum gates, GLB header/positions/indices, and catalogue export. Not a complete repository test run or macOS hardware benchmark.

## High-Performance Sparse TSDF, Spatial Indexing, Profiles, Estimator & Tile Integrity (Phase 5)

- **5.1 Spatial Indexing (`spatial_index.py`, `tiles.py`, `submap_ba.py`, `appearance.py`, `uv_texture.py`):** Median-split `AABBTree` (`query`, `query_pairs`, `query_frustum` with monotonic BVH pruning), `SpatialHashGrid3D`, `cKDTree` helpers, and room partitioning (`partition_by_room`) accelerate frame-to-tile visibility, submap overlap constraints, texture projection, and incremental tile extension with zero false negatives relative to exhaustive checks.
- **5.2 Optional Sparse TSDF (`sparse_tsdf.py`, `tiles.py`):** `SparseVolume` implements voxel-block hashing ($8^3$ blocks), ray-frustum active block detection with empty-space skipping, optional LRU out-of-core disk spill (`sparse_out_of_core`), and matching confidence/range weighting + 8-corner marching cubes surface extraction (`backend="sparse"`), verified against the dense CPU/Metal reference backend before replacing defaults.
- **5.3 Reconstruction Profiles & Modes (`reconstruction_profiles.py`, `studio.py`, `studio.html`, `__main__.py`, `ScanMergeStudioMac/ReconstructionView.swift`):** Exposes starting presets `Preview` (50 mm / 64 / 4 / step 4 / conf 1 / 512), `Standard` (20 mm / 96 / 4 / step 2 / conf 2 / 1024), `High` (10 mm / 96 / 6 / step 1 / conf 2 / 2048), and `Ultra` (5 mm / 64 / 8 / step 1 / conf 2 / 4096), alongside `Custom` and hardware-aware `auto_hardware` (`detect_host_memory_gib`, `metal_capability`). Supports `full`, `geometry_only`, `texture_only`, `selected_region`, `selected_room`, and `incremental` modes consistently across CLI, Studio API/UI, and native Mac Studio app.
- **5.4 Calibrated Estimator (`estimator.py`, `POST /api/reconstruct/estimate`, `scanmerge3d estimate`):** Estimates total voxels, total/non-empty tiles, peak working RAM, Metal GPU memory budget, temporary disk, UV/vertex texture memory, and expected output size with limit warnings — omitting invented processing times/ETAs.
- **5.5 Tile Integrity (`tile_integrity.py`, `tiles.py`):** Records `fingerprint_version = 2`, SHA-256 `reconstruction_fingerprint`, `backend_provenance`, and `config_provenance` per tile and tileset; validates deterministic half-open tile ownership (`validate_tile_ownership`); rejects stale cached tiles across alignment/input changes; checks boundary consistency (`check_boundary_consistency`) and optionally welds shared boundary seams (`weld_tile_seams`).

Status: implemented and tested via `pytest` (`tests/test_phase5_reconstruction.py`) and native macOS app compilation (`apps/macos-app/build.sh`); multi-room architectural hardware benchmarks remain pending.
