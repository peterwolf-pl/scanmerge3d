# Photographic vertex-color reconstruction (prototype)

Run with the same captures used to generate the completed TSDF tiles:

```bash
python -m scanmerge3d.appearance ~/ScanMergeWorkspace/tiles/workshop ~/ScanMergeWorkspace/scenes/workshop-color ~/ScanMergeWorkspace/captures/A.scanmerge --building MKA --floor Ground --room Workshop
```

The exporter checks the depth/pose source fingerprints against the TSDF manifest, projects vertices into original calibrated RGB frames, accepts only observations with four high-confidence neighboring depth samples agreeing within 30 mm by default, and ranks candidates by depth agreement, distance, unsigned surface-normal angle and available sharpness metadata. Bilinear RGB sampling occurs in linear color space. A single best observation is selected per vertex; no generative fill. Unobserved vertices use neutral gray and are counted separately. NPY sidecars retain frame indices (-1 unobserved); scene.json includes source RGB hashes. Each tile is processed independently and exports normalized linear RGBA8 COLOR_0 in GLB. Originals remain unchanged.

This is vertex color, NOT high-resolution UV texturing. Detail is limited by geometry density. Strict depth gates may leave uncolored regions; seams, exposure differences, inaccurate normals, depth/RGB calibration and unoptimized camera drift may produce artifacts.

## Phase 7: Bounded Block UV Baking, Masking Modes & Quality Harmonization

- **Bounded block-based baking (`uv_texture.py`, `appearance.py`):** Configurable processing blocks (`128`, `256`, `512`) with `float32` accumulation, spatial camera candidate filtering (`AABBTree`), LRU `BoundedFrameCache` (byte- and count-bounded), progressive block checkpoints with clean cancellation (`BakingCancelledError`) and resume, and `8192x8192` atlas protection (`validated_bounded_baking=True` + `allow_8192=True` required).
- **Explicit AprilTag masking modes (`normalize_tag_mask_mode`):**
  - `archival`: preserves original markers in texture maps.
  - `prefer_clean` (default, migration from legacy `mask_tags=True`): prefers unmarked views and falls back to marked views only when no unmarked sample covers a texel.
  - `strict_clean`: excludes all detected marker pixels from color baking and exposure/white-balance estimation, writes `-missing-coverage.png` for uncolored texels without inpainting or reusing masked pixels, and preserves original photographs intact.
- **Photographic quality & optional visualization compression:** Weighted log-exposure harmonization, bounded diagonal white-balance normalization (`estimate_white_balance_gains`), border/angle/sharpness/depth-discontinuity gating, optional 2-band Laplacian multi-band blending, surface texel density reporting (`texels_per_m2`), lossless archival PNG preservation, and optional `toktx`/`basisu` KTX2 visualization asset generation (`export_ktx2_texture`). Metal shader projection evaluation is reported honestly as inactive (`cpu_bounded_float32_blocks`).

## Studio preview

Export directly under the workspace scenes directory, refresh the scene list and load the colored catalogue. The streaming renderer reads the normalized RGBA8 COLOR_0 accessor, converts linear color to display sRGB and includes color buffers in its geometry budget. Toggle Geometry only to inspect relief without photographic color. This remains a specialized ScanMerge tile renderer, not a general glTF texture/material renderer. The three new Python tests cover synthetic depth rejection, GLB color packing and a small colored scene export; all three passed in GitHub Actions on commit bab299a (51 passed, one unrelated fixture failed). Five isolated local checks of the copied projection functions also passed. Browser behavior requires verification.
