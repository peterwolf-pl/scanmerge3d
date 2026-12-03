# Local streaming scene prototype

Create a streaming catalogue from completed TSDF tiles:

```bash
python -m pip install -e '.[test,studio,fusion]'
python -m scanmerge3d.lod ~/ScanMergeWorkspace/tiles/room-a ~/ScanMergeWorkspace/scenes/room-a --building MKA --floor Ground --room Workshop
```

Level 0 contains the original tile geometry. Levels 1–3 use interior vertex clustering at 2, 4 and 8 times the source voxel spacing, retaining a boundary band. A level is omitted if it does not reduce triangle count. Duplicate/degenerate triangles are removed. Original tiles are never modified. The exporter records the maximum vertex displacement, which is not a Hausdorff/surface-error bound; clustering may alter topology and is not suitable for measurement or archival geometry. Boundary retention does not prove a welded or crack-free mesh.

Each asset is a self-contained untextured GLB with metric placement. A scene manifest identifies building, floor, room, reference, tile bounds, LODs, byte sizes and hashes. This is a private ScanMerge catalogue, not OGC 3D Tiles. Different scenes are not automatically aligned merely because they share a building label.
