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
