# Photographic vertex-color reconstruction (prototype)

Run with the same captures used to generate the completed TSDF tiles:

```bash
python -m scanmerge3d.appearance ~/ScanMergeWorkspace/tiles/workshop ~/ScanMergeWorkspace/scenes/workshop-color ~/ScanMergeWorkspace/captures/A.scanmerge --building MKA --floor Ground --room Workshop
```

The exporter checks the depth/pose source fingerprints against the TSDF manifest, projects vertices into original calibrated RGB frames, accepts only observations with four high-confidence neighboring depth samples agreeing within 30 mm by default, and ranks candidates by depth agreement, distance, unsigned surface-normal angle and available sharpness metadata. Bilinear RGB sampling occurs in linear color space. A single best observation is selected per vertex; no generative fill. Unobserved vertices use neutral gray and are counted separately. NPY sidecars retain frame indices (-1 unobserved); scene.json includes source RGB hashes. Each tile is processed independently and exports normalized linear RGBA8 COLOR_0 in GLB. Originals remain unchanged.

This is vertex color, NOT high-resolution UV texturing. Detail is limited by geometry density. Strict depth gates may leave uncolored regions; seams, exposure differences, inaccurate normals, depth/RGB calibration and unoptimized camera drift may produce artifacts. No exposure harmonization, mesh z-buffer visibility, atlas baking, color-preserving LOD or tag removal yet. Only LOD0 is exported. Device and browser validation remain pending.

## Studio preview

Export directly under the workspace scenes directory, refresh the scene list and load the colored catalogue. The streaming renderer reads the normalized RGBA8 COLOR_0 accessor, converts linear color to display sRGB and includes color buffers in its geometry budget. Toggle Geometry only to inspect relief without photographic color. This remains a specialized ScanMerge tile renderer, not a general glTF texture/material renderer. The three new Python tests cover synthetic depth rejection, GLB color packing and a small colored scene export; all three passed in GitHub Actions on commit bab299a (51 passed, one unrelated fixture failed). Five isolated local checks of the copied projection functions also passed. Browser behavior requires verification.
