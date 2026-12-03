# Bounded TSDF surface reconstruction

Use the optional fusion dependency group (scikit-image, CPU compatible). The algorithm integrates confidence-weighted signed projective depth residuals on a metric grid. It uses chunked projection and an explicit 8 million voxel cap to bound the working volume; it is not a sparse out-of-core engine. Reconstruct a selected room or machine region, not the entire museum at once. Adjacent volumes are not stitched yet.

Example for an aligned network produced by Studio:

```bash
python -m pip install -e '.[test,studio,fusion]'
python -m scanmerge3d.fusion ~/ScanMergeWorkspace/captures/A.scanmerge ~/ScanMergeWorkspace/captures/B.scanmerge --network ~/ScanMergeWorkspace/results/JOB/network.json --bounds -2 -1 -4 2 2 0 --voxel-mm 20 --output room.ply
```

Bounds must be chosen from actual geometry in the reference ARKit session frame (X right, Y up, Z convention per session). Example coordinates are illustrative. With one capture omit --network. With multiple captures a successful network with exact folder names is mandatory. Network output from the CLI uses filename stems, so ensure keys match the capture folder names or use Studio output.

Default voxel size 20 mm, truncation 4 voxels, confidence level 2, minimum accumulated weight 2. Voxel size is a sampling setting, not measured accuracy. Unknown cells are excluded conservatively from mesh extraction. No hole filling, texture, global camera adjustment, color mesh or automated tile stitching. Nearest depth sample and pinhole projection assume verified ARKit calibration. Field validation is mandatory.

The binary PLY has XYZ vertices and triangular faces. View in a mesh-capable application. The existing Studio point-cloud preview cannot load triangle meshes yet. Synthetic tests validate a planar surface and budget guards, not field quality.
