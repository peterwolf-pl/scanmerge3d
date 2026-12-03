# ScanMerge3D

Native iOS capture and local Mac reconstruction for cultural heritage, initially the Museum of Artistic Books in Lodz. The full product specification remains in the original `prompt` file.

## Status

Feasibility build: printable AprilTag 36h11 labels, per-sheet registry, metric rigid registration, native SwiftUI/ARKit RGB/pose/depth/confidence disk recorder, offline multi-view AprilTag corner reconstruction, and streaming colored PLY depth export. Not yet a complete scanner. Native iOS compilation and real device validation are pending; CAD import, global session alignment, bounded TSDF and local previews have since been added. Native tag detection, hardware validation, full-resolution streaming and automatic machine placement remain pending.

## Run on a Mac

Use Python 3.11-3.13 (native arm64 on Apple Silicon).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
mkdir -p output
scanmerge3d markers --first-id 0 --count 20 --size-mm 75 --output output/markers.pdf
```

Print at 100% / Actual size. Verify the 100 mm calibration line and the black-border width with a physical ruler. Keep the white quiet zone. Do not use adhesive on historic surfaces without conservation approval.

## Install the native capture prototype

```bash
brew install xcodegen
cd apps/ios
bash prepare-apriltag.sh
xcodegen generate
open ScanMergeCapture.xcodeproj
```

Select your signing team and physical iPhone in Xcode. See apps/ios/README.md. Export the entire capture directory via Files or Finder.

## Process independent captures

Fill measured_size_m in a copy of the marker registry using actual measured print sizes. Use the same physical markers in both scans.

```bash
python -m scanmerge3d.capture /path/first.scanmerge measured-markers.json --output output/first.json
python -m scanmerge3d.capture /path/second.scanmerge measured-markers.json --output output/second.json
scanmerge3d align output/second.json output/first.json --threshold-mm 15 --output output/alignment.json
python -m scanmerge3d.pointcloud /path/first.scanmerge --output output/first.ply
python -m scanmerge3d.pointcloud /path/second.scanmerge --alignment output/alignment.json --output output/second-aligned.ply
```

Open both PLY files in a point cloud viewer. They share the first session's coordinate frame. The PLY files contain unoptimized metric depth samples, not a fused mesh. RGB-only sessions cannot generate depth clouds.

See docs/CAPTURE_V1.md and docs/DATA_FORMAT.md. Three consistent common tags are required by default. Thresholds are experimental residual gates, not absolute accuracy.

Allocate non-overlapping tag ID ranges across sheets in the same project until a persistent global registry is implemented.

## Development

See AGENTS.md and docs/ARCHITECTURE.md. Keep the original data immutable. Never add actual museum scans or floor plans to this public repository.

## Local Studio

Install `python -m pip install -e '.[test,studio]'` and run `python -m scanmerge3d.studio ~/ScanMergeWorkspace`. Open the local interface at port 8765. See docs/STUDIO.md. Capture v2 rotates storage segments without resetting tracking; see docs/CAPTURE_V2.md.

## Multi-session registration

The Studio now supports a network of up to 100 sessions and a persistent SQLite measured marker registry. See docs/NETWORK.md. The global session optimizer uses marker corners, not per-camera bundle adjustment. Do not treat successful alignment as a surveyed accuracy certificate.

## CAD plans and 3D preview

Copy DXF files into the workspace `plans` directory. In Studio, load a plan, toggle layers and use click-to-place to populate marker coordinates. After processing a scan network, inspect sampled aligned clouds in the local WebGL2 viewer. See docs/CAD_VIEWER.md for supported entities, unit overrides and current limitations. Direct DWG import and CAD-to-scan alignment are not implemented.

## Surface reconstruction and optional ICP

Install `python -m pip install -e '.[test,studio,fusion]'`. The confidence-weighted bounded TSDF module creates triangular PLY meshes in explicit metric regions; see docs/FUSION.md. The optional ICP CLI produces review-only correction proposals, validated against original marker observations; see docs/REFINEMENT.md. Neither module modifies source captures or automatically replaces approved transforms.

## High-resolution machine reconstruction

Optional native Apple RealityKit worker: build in apps/macos-objectcapture with SwiftPM. Start Studio with --objectcapture-worker pointing at its executable. Each object uses an independent folder of original still images, producing a textured USDZ. The placement CLI estimates a separately validated similarity transform from explicit paired control landmarks and withheld checkpoints; it does not modify source assets. See docs/OBJECT_CAPTURE.md. RealityKit build and field validation are pending.

## Secure local transfer

Start the separate HTTPS receiver with `python -m scanmerge3d.transfer ~/ScanMergeWorkspace --cert /path/to/cert.pem --key /path/to/key.pem`. The native iOS Transfer to Mac screen supports foreground file-level resume and verified publication. See docs/TRANSFER.md for certificate setup and limits. Native build and device validation are pending.

Native tag36h11 detection now uses the pinned AprilTag 3.4.5 C library on recorded frames. See docs/NATIVE_APRILTAG.md. Live IDs are sampled, not a graphical overlay. Native compilation remains pending.

## Intelligent capture

Adaptive keyframes, motion and low-detail guidance, timed fallback, sparse depth coverage preview and native tag observation counts are now implemented in the iOS prototype. The Mac preflight is available in Studio or `python -m scanmerge3d.quality PATH.scanmerge`. See docs/INTELLIGENT_CAPTURE.md. Run `bash apps/ios/test-policy.sh` to verify pure Swift policy logic without ARKit.

## Museum-scale tiled TSDF

Use `python -m scanmerge3d.tiles` to reconstruct a metric ROI as independently resumable PLY tiles on a shared lattice. See docs/TILED_RECONSTRUCTION.md. The manifest is ScanMerge-specific, not OGC 3D Tiles.

Use `python -m scanmerge3d.glb_tiles SOURCE_TILES OUTPUT_SCENE --building MKA --floor Ground --room Workshop` to export self-contained untextured GLB tiles and scene metadata. See docs/TILED_RECONSTRUCTION.md.

## Streaming LOD scenes

Run `python -m scanmerge3d.lod SOURCE_TILES ~/ScanMergeWorkspace/scenes/ROOM --building MKA --floor Ground --room Workshop` and select the catalogue in Studio. See docs/SCENE_STREAMING.md. The renderer is a bounded local preview, not an OGC 3D Tiles renderer.

## Derivative room compositions and experimental 3D Tiles export

Use `python -m scanmerge3d.compose` to combine reviewed machine versions with conservatively masked copies of room tiles. The composition retains separate machine assets and their placement matrices; see docs/SCENE_COMPOSER.md. Use `python -m scanmerge3d.ogc_tiles` to export full-resolution room GLBs from a streaming catalogue to an experimental local Cartesian 3D Tiles 1.1 hierarchy; see docs/OGC_TILES.md. These exports do not alter original captures or archival geometry. Object compositions are not yet displayed by Studio or included in the 3D Tiles export.

## Photographic vertex colors

Run `python -m scanmerge3d.appearance SOURCE_TILES OUTPUT_SCENE CAPTURE...` with the original capture directories. The exported GLB tiles contain depth-checked linear vertex colors and frame-observation provenance. Studio supports color and geometry-only previews. See docs/APPEARANCE.md. UV texture atlases and exposure harmonization are not implemented.
