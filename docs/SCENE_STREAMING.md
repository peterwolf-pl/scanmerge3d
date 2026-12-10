# Local streaming scene prototype

Create a streaming catalogue from completed TSDF tiles:

```bash
python -m pip install -e '.[test,studio,fusion]'
python -m scanmerge3d.lod ~/ScanMergeWorkspace/tiles/room-a ~/ScanMergeWorkspace/scenes/room-a --building MKA --floor Ground --room Workshop
```

Level 0 contains the original tile geometry. Levels 1–3 use interior vertex clustering at 2, 4 and 8 times the source voxel spacing, retaining a boundary band. A level is omitted if it does not reduce triangle count. Duplicate/degenerate triangles are removed. Original tiles are never modified. The exporter records the maximum vertex displacement, which is not a Hausdorff/surface-error bound; clustering may alter topology and is not suitable for measurement or archival geometry. Boundary retention does not prove a welded or crack-free mesh.

Each asset is a self-contained untextured GLB with metric placement. A scene manifest identifies building, floor, room, reference, tile bounds, LODs, byte sizes and hashes. This is a private ScanMerge catalogue, not OGC 3D Tiles. Different scenes are not automatically aligned merely because they share a building label.

## Studio viewer

Put the generated catalogue directly under the workspace scenes directory. Refresh the scene selector in Studio and load a scene. The renderer supports only ScanMerge-generated GLB files with positions and triangle indices. It uses conservative bounding-sphere view selection, screen-size LOD heuristics, one asynchronous tile request, a maximum of 32 selected tiles, 32 MiB per asset and a 128 MiB geometry budget. Nonselected GPU buffers are released; no full-scene mesh is assembled. This budget does not include browser overhead, other canvases, or all transient decoded buffers. Tile requests are local and manifest-allowlisted. Export verifies hashes; serving checks size, not a fresh hash on each request. Failed tiles require reloading the scene. The viewer does not render arbitrary textured GLBs or USDZ objects. LOD transitions may pop, and a view under the budget can omit tiles. No field or browser performance benchmark has been run.

## Hierarchical Project Model & Read-Only Inventory (Phase 9)

- **Selective Lazy Hierarchy (`src/scanmerge3d/museum_hierarchy.py`, `hierarchy/project.json`, `hierarchy/rooms/<uuid>.json`):** Models `Project -> Building -> Floor -> Room -> Objects` with stable UUIDs, metric `SE(3)` transforms referenced to building metric frames, building/floor/room/object visibility controls, independent object LODs, and per-room lazy JSON sidecars so unselected rooms are never loaded into memory during `stream_selective` (`/api/hierarchy/stream`).
- **Optional Read-Only `baza.mkal.pl` Inventory Adapter (`src/scanmerge3d/inventory_baza.py`):** Disabled by default (`enabled=False`), strictly read-only, and never assumes undocumented HTTP endpoints (supports offline `local_snapshot` JSON or an explicitly configured HTTPS URL template via `/api/inventory/config`).

## SSE Streaming Planner & Experimental Photorealistic Mode (Phase 11)

- **View-Dependent SSE Streaming (`src/scanmerge3d/streaming_planner.py`, `studio-scene.js`, `POST /api/scenes/{scene_name}/stream-plan`):** Uses `AABBTree.query_frustum` for hierarchical view-frustum culling, selects the coarsest LOD satisfying projected screen-space error `sse_px <= max_sse_px` (configurable `SSE px` and `Budget MiB` in Studio via `setStreamSsePx` / `setStreamStreamingBudgetMiB`), enforces byte memory budgets, and populates a bounded `background_prefetch` queue.
- **Experimental Gaussian Splatting (`src/scanmerge3d/gaussian_splats.py`, `/api/experimental/splats`, `scanmerge3d splats`):** Builds metric-pose-aligned 3DGS binary PLY assets strictly separated under `<workspace>/experimental_splats/<name>/` (`is_metric_ground_truth: False`, `never_substitute_metric_geometry: True`). Web Studio provides an explicit presentation mode switch (`Metric reconstruction` vs `Photorealistic visualization (experimental splats)`).
