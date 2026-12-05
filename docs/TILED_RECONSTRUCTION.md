# Museum-scale tiled TSDF (prototype)

Choose the ROI in the common reference session frame (meters, Y up). The engine snaps the upper boundary outward to a common integer lattice and divides the region into nonoverlapping cores with a four-voxel halo. A conservative frustum test skips frames that cannot see the halo. Only one dense TSDF tile is allocated at a time; each tile uses the same global sample coordinates. Triangle centroids assign ownership to one core. This avoids duplicate ownership, but is not yet a welded or guaranteed crack-free surface.

```bash
python -m pip install -e '.[test,studio,fusion]'
python -m scanmerge3d.tiles ~/ScanMergeWorkspace/captures/A.scanmerge --bounds -4 -1 -5 4 3 2 --voxel-mm 20 --tile-cells 96 --output ~/ScanMergeWorkspace/tiles/room-a
```

For multiple captures provide --network pointing to a successful Studio network.json. Bounds are illustrative, not measured. Run the same command again to resume. The config includes a SHA-256 fingerprint of the used depth/confidence inputs, metadata and transforms. Completed tile directories are atomically published and validated by checksums on reuse. A failed or interrupted job does not overwrite completed tiles. Do not edit source captures during processing. A single process lock prevents concurrent runs in the same output directory.

Output: config.json, tile-ID/mesh.ply (if observed), tile-ID/tile.json, and tileset.json after completion. This is a ScanMerge-specific manifest, NOT an OGC 3D Tiles tileset. Empty tiles are recorded rather than fabricated. A 96-cell core at 20 mm covers 1.92 m per axis. The maximum tile count is 10,000, frame index 100,000, and working volume 8 million voxels. All frames are indexed in memory; this is not a sparse out-of-core voxel hash. Actual peak memory includes mesh extraction. No color textures, seam welding, LOD, browser mesh rendering or automatic ROI detection yet. Real device and architectural field validation remain required.

## GLB catalogue

Export verified tile meshes to independent GLB 2.0 assets:

```bash
python -m scanmerge3d.glb_tiles ~/ScanMergeWorkspace/tiles/room-a ~/ScanMergeWorkspace/scenes/room-a --building MKA --floor Ground --room Workshop
```

Each GLB stores tile-relative vertices and a node translation to the reference frame. The exporter checks the PLY checksum and vertex/face counts and processes tiles individually. The resulting scene.json preserves building/floor/room labels, reference, resolution, bounding boxes and GLB checksums. No full museum mesh is assembled. This is a local catalogue, not OGC 3D Tiles or a streaming scene graph. The exported meshes contain geometry and a neutral material, no captured textures or explicit normals. LOD and real-time visibility selection remain pending.

Five isolated synthetic tests passed on Linux using the new tile and GLB modules and copied required TSDF, calibration and raster routines: tile ownership, frustum rejection, four-tile surface and resume/checksum gates, GLB header/positions/indices, and catalogue export. Not a complete repository test run or macOS hardware benchmark.
