# ScanMerge3D

**Native iPhone capture and local Mac reconstruction for large, high-detail cultural heritage collections.**

![ScanMerge3D architecture](docs/images/architecture.svg)

ScanMerge3D is an experimental digital documentation system designed for the **Museum of Artistic Books in Lodz, Poland (Muzeum Książki Artystycznej, MKA)**. The goal is to reconstruct historic interiors and printing machinery at a level of detail that cannot reliably be captured as a single large mobile scan.

Instead of building one enormous mesh, ScanMerge3D records smaller independent metric sessions, connects them through physical AprilTag markers, reconstructs bounded regions on a Mac, and preserves detailed machine assets separately from the architectural model.

The project is native-first: **SwiftUI and ARKit on iPhone, local Python reconstruction on macOS, optional native RealityKit Object Capture, and a local web-based Studio on Mac.** No browser camera capture, mandatory cloud service or NVIDIA GPU is required by the implemented pipeline.

> **Development status:** experimental feasibility build. The Python suite passed **52/52 tests** in both push and pull-request CI at commit `ee807fc`. This is not a production-ready scanner or a claim of surveyed accuracy. Native iOS and RealityKit compilation, real-device calibration, end-to-end field tests and Safari performance are still pending. All illustrations below are original explanatory schematics, not screenshots or actual museum scan results.

## Contents

- [Why ScanMerge3D](#why-scanmerge3d)
- [Architecture and workflow](#architecture-and-workflow)
- [Feature status](#feature-status)
- [Quick start on Mac](#quick-start-on-mac)
- [Native iOS setup](#native-ios-setup)
- [Reference survey and CAD](#reference-survey-and-cad)
- [Intelligent capture](#intelligent-capture)
- [Secure transfer](#secure-transfer)
- [Metric registration and quality control](#metric-registration-and-quality-control)
- [Surface reconstruction](#surface-reconstruction)
- [Museum-scale tiles and streaming](#museum-scale-tiles-and-streaming)
- [High-detail objects and composition](#high-detail-objects-and-composition)
- [Photographic appearance](#photographic-appearance)
- [Export formats](#export-formats)
- [Workspace and provenance](#workspace-and-provenance)
- [Testing and field validation](#testing-and-field-validation)
- [Roadmap](#roadmap)
- [Technical documentation](#technical-documentation)

## Why ScanMerge3D

Large interiors, repeated machines, dark cast iron, reflective parts and long capture trajectories challenge mobile scanning. Long sessions accumulate tracking drift, and high-resolution monolithic meshes can exhaust memory.

ScanMerge3D separates the work into independently manageable layers:

| Layer | Purpose |
| --- | --- |
| L0 - reference survey | Stable metric marker network, measured scale and independent checkpoints |
| L1 - building shell | Walls, floors, ceilings, openings and connectivity |
| L2 - room contents | Spatial context, furniture and lower-resolution equipment |
| L3 - machine assets | Independent high-resolution photogrammetry with inventory IDs |
| L4 - details | Separately documented mechanisms, plates and small parts |

The hierarchy is a design goal. Current data structures support reference sessions, room-labelled scenes and versioned objects; the full building/floor/room/detail scene graph is not yet implemented.

## Architecture and workflow

| Component | Technology | Responsibility |
| --- | --- | --- |
| iOS capture | SwiftUI, ARKit, CoreVideo, CryptoKit, native AprilTag C | Sample images, poses, depth, quality and marker observations |
| Transfer | URLSession, FastAPI, HTTPS, SHA-256 | File-level resume and verified session publication |
| Registration | NumPy, SciPy, OpenCV | Metric corner triangulation, robust alignment and session graph |
| Geometry | NumPy, scikit-image | RGB-D export, TSDF fusion, Marching Cubes and tiles |
| Object worker | SwiftPM, RealityKit | Local photo-based USDZ reconstruction |
| Studio | FastAPI, SQLite, Canvas, WebGL2 | CAD plans, markers, jobs, diagnostics, cloud and tile previews |
| Storage | Filesystem, JSON, SQLite | Immutable captures, reviewed object versions, derived exports |

**End-to-end field workflow:**

1. Prepare floor plans, unique markers and independent reference measurements.
2. Place measured AprilTags on conservation-safe supports; capture neighbouring sessions with shared tags.
3. Record RGB, poses and depth in native iOS; inspect live guidance.
4. Copy or transfer complete capture packages to Mac.
5. Preflight observations, build a metric session network and inspect alignment.
6. Reconstruct room geometry in bounded TSDF regions; export and stream GLB tiles.
7. Photograph important machines independently, build USDZ models and validate their placement with withheld checkpoints.
8. Generate reviewed derivative compositions and photographic vertex colors without changing archival inputs.

## Feature status

| Module | Current state |
| --- | --- |
| Printable tag36h11 sheets and metric registration | Implemented; synthetic tests |
| Native ARKit RGB / LiDAR recorder and segmentation | Prototype; device build and calibration pending |
| Native AprilTag 3.4.5 detection and adaptive keyframes | Prototype; pure Swift policy checks, native build pending |
| Secure HTTPS transfer with resume | Implemented protocol; physical device and TLS deployment tests pending |
| DXF plans, SQLite markers, local Studio | Implemented; browser field validation pending |
| Multi-session graph and ICP proposals | Implemented; no global camera bundle adjustment |
| TSDF, tiled PLY, GLB, approximate LOD | Implemented; synthetic tests |
| RealityKit Object Capture | Native worker code; actual Mac reconstruction pending |
| Sim(3) placement and versioned object catalogue | Implemented; synthetic tests |
| Reviewed object composition and OBB masking | Implemented CLI; combined object rendering pending |
| Local GLB streaming with vertex colors | Implemented preview; browser validation pending |
| Experimental 3D Tiles 1.1 export | Room-only structure; external conformance validation pending |
| UV texture atlases, direct DWG, CAD-to-scan calibration | Planned |

## Quick start on Mac

Recommended development environment: Apple Silicon Mac, Python 3.11-3.13 (native arm64), sufficient SSD space, and Xcode for the native components.

On the current development branch:

```bash
git clone https://github.com/peterwolf-pl/scanmerge3d.git
cd scanmerge3d
git checkout feature/phase-0-registration

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,studio,fusion]'
python -m pytest -q

python -m scanmerge3d.studio ~/ScanMergeWorkspace
```

Open `http://127.0.0.1:8765` on the Mac. The Studio binds to loopback; the optional transfer receiver is separate. Use trusted local files. The Studio provides a local job queue, capture list, marker registry, CAD editor, point-cloud preview, scene streaming, object worker and diagnostics. Reconstruction results remain on disk, but processing job history is not fully persistent in the UI.

## Native iOS setup

The capture prototype targets iOS 17+. An iPhone with LiDAR, such as a compatible iPhone 15 Pro or 17 Pro, is required for depth capture and TSDF. RGB-only phones can record RGB and poses, but do not produce LiDAR depth clouds.

```bash
brew install xcodegen
cd apps/ios
bash prepare-apriltag.sh
xcodegen generate
open ScanMergeCapture.xcodeproj
```

Select your signing team and physical iPhone in Xcode. The preparation script downloads the pinned AprilTag 3.4.5 source and checks its commit. Camera access is required. Local network access is needed for transfer.

See [iOS setup](apps/ios/README.md) and [native AprilTag](docs/NATIVE_APRILTAG.md). Actual compilation and capture on an iPhone still need to be verified.

## Reference survey and CAD

![Reference network and shared tags](docs/images/reference-network.svg)

Use unique **AprilTag tag36h11** labels, not QR codes or ArUco marker families. The 587 available IDs must be allocated without physically duplicating tags within a workspace. Typical label sizes range from 20 to 250 mm; sheet layout limits also apply.

```bash
mkdir -p output
scanmerge3d markers --first-id 0 --count 20 --size-mm 75 --output output/markers.pdf
```

The generator produces vector A4 PDFs and a JSON registry. Print at 100% / Actual size; verify the 100 mm calibration line, the black-border width and the quiet zone. Enter the actual measured tag size, not merely the nominal size. Avoid adhesive, coatings and any other interventions on historic objects without conservator approval; use freestanding or conservation-safe supports.

For CAD plans:

- Convert DWG to DXF using a suitable CAD application. Direct DWG import is not implemented.
- Copy DXF files into the workspace `plans/` folder. Filenames identify floors.
- The importer reads supported modelspace lines, polylines, arcs, circles, splines and block geometry, preserves layers and converts drawing units to meters. Unitless plans require an explicit conversion.
- Pan, zoom, toggle layers and click on the plan to populate marker positions. Store measured width, floor, room, XYZ and yaw in SQLite.

CAD positions remain approximate metadata until a surveyed CAD-to-reference transformation is implemented. Do not treat them as absolute constraints in the current session optimizer. Once the SQLite registry contains entries, it supersedes the legacy measured-marker JSON registry.

See [CAD viewer](docs/CAD_VIEWER.md), [calibration](docs/CALIBRATION.md) and [registry workflow](docs/STUDIO.md).

## Intelligent capture

![Native capture and depth coverage schematic](docs/images/native-capture.svg)

The app stores original RGB frames, camera intrinsics, metric ARKit transforms, timestamps, depth and confidence where supported, native AprilTag IDs and corners, and per-frame quality metadata. Capture storage rotates at approximately 120 seconds or 240 committed frames without resetting tracking. Independent scans still have separate coordinate frames.

| Adaptive parameter | Initial value |
| --- | ---: |
| Minimum interval | 250 ms |
| Translation from last committed pose | 40 mm |
| Rotation from last committed pose | 5° |
| Stationary refresh | 1.5 s |
| Maximum motion speed | 0.65 m/s |
| Maximum angular speed | 60°/s |
| Timed fallback | 500 ms |

Adaptive capture uses motion estimates and a sparse luminance-Laplacian score. The filter can incorrectly reject dark or low-texture surfaces; timed mode bypasses these gates while retaining measurements. The app displays sampled tag IDs, counts of unique observed tags and a top-down preview of high-confidence depth cells (25 cm, up to 50,000 cells). This is not a completeness percentage or validated marker pose. A true graphical tag overlay and synchronized high-resolution still capture remain pending.

The recorder bounds in-flight frames and includes tracking, thermal and disk-space guards. The actual capture cadence depends on device performance.

See [Intelligent Capture](docs/INTELLIGENT_CAPTURE.md), [capture format v1](docs/CAPTURE_V1.md) and [capture format v2](docs/CAPTURE_V2.md).

## Secure transfer

![Secure local iPhone-to-Mac transfer](docs/images/transfer.svg)

Finished capture packages can be exported through Files/Finder or transferred through the native Transfer to Mac screen.

```bash
python -m scanmerge3d.transfer ~/ScanMergeWorkspace \
  --host 0.0.0.0 \
  --cert /path/to/server-cert.pem \
  --key /path/to/server-key.pem
```

Use a certificate trusted by iOS with a SAN matching the exact receiver address. Keep the receiver private, firewall port 8766, and enter the HTTPS address and generated pairing token in the iPhone app. Never disable TLS verification.

The receiver checks the length and SHA-256 of every declared file, retains verified partial transfers for file-level resume, and atomically publishes complete sessions. Original iPhone data is retained. Current limits: 32 MiB per file, 100,000 files, 100 GiB per session. Foreground transfers only, manual pairing, no Bonjour, automatic retry or within-file resume.

See [transfer protocol and setup](docs/TRANSFER.md).

## Metric registration and quality control

The Mac detector reconstructs the four metric corners of each tag from calibrated observations across multiple camera views. It requires sufficient baseline, positive depth, bounded reprojection errors and consistency with the measured marker size.

Pairwise rigid alignment uses robust tag consensus and a proper rotation (SE(3)); metric LiDAR is never rescaled. The global session graph uses a quality-ranked spanning tree and robust least-squares over accepted shared tag-corner constraints. The reference stays fixed. Up to 100 sessions can participate in one optimization, including indirectly connected sessions. Export readiness fails on disconnected sessions, optimizer nonconvergence or inconsistent accepted edges.

This is not per-camera bundle adjustment, and it cannot correct internal ARKit drift.

For the simplest two-session CLI workflow, enter measured sizes in a copy of the generated registry:

```bash
python -m scanmerge3d.quality /path/first.scanmerge
python -m scanmerge3d.capture /path/first.scanmerge measured-markers.json --output output/first.json
python -m scanmerge3d.capture /path/second.scanmerge measured-markers.json --output output/second.json
scanmerge3d align output/second.json output/first.json --threshold-mm 15 --output output/alignment.json
python -m scanmerge3d.pointcloud /path/first.scanmerge --output output/first.ply
python -m scanmerge3d.pointcloud /path/second.scanmerge --alignment output/alignment.json --output output/second-aligned.ply
```

Studio supports the equivalent pairwise workflow and the multi-session network. The default 15 mm tag residual gate is provisional, not a statement of absolute accuracy. The point-cloud viewer samples up to 100,000 points per scan and five scans per view.

An optional trimmed point-to-point ICP proposal can improve local geometry agreement. It bounds translation at the source centroid to 30 mm, rotation to 2°, requires 30% overlap by default and checks that existing marker residuals do not deteriorate by more than 2 mm. Nearly planar overlap is rejected. ICP never automatically overwrites the approved alignment; it is not GICP or point-to-plane ICP.

```bash
python -m scanmerge3d.refine output/second-aligned.ply output/first.ply \
  --source-tags output/second.json --target-tags output/first.json \
  --alignment output/alignment.json --output output/refinement-proposal.json
```

See [session network](docs/NETWORK.md), [ICP proposal](docs/REFINEMENT.md) and [quality assurance](docs/QUALITY_ASSURANCE.md).

## Surface reconstruction

![TSDF reconstruction stages](docs/images/tsdf.svg)

The confidence-weighted TSDF (truncated signed distance field) integrates depth observations in an explicitly selected metric volume. The implementation uses bounded dense volumes, chunked projection, confidence weighting, and Marching Cubes to extract observed triangular surfaces. Unobserved cells are excluded conservatively. It does not invent hidden geometry or fill holes.

| Application | Example voxel spacing |
| --- | ---: |
| Building context | 30-50 mm |
| Room surfaces | 15-20 mm |
| Large machine context | 10 mm |
| Small regions | 5 mm |
| Detail experiments | 3 mm |

These are **sampling settings**, not demonstrated LiDAR accuracy. Smaller voxels increase computation and cannot create missing sensor detail. High-detail machines should use independent photogrammetry.

```bash
python -m scanmerge3d.fusion /path/first.scanmerge \
  --bounds -2 -1 -4 2 2 0 --voxel-mm 20 --output output/room.ply
```

Bounds must be selected from real geometry in the reference session; the command uses illustrative coordinates. Multiple captures require a successful network JSON with matching capture directory names. The bounded volume allows at most 8 million voxels. See [fusion](docs/FUSION.md).

## Museum-scale tiles and streaming

![Shared TSDF lattice and tile processing](docs/images/tiled-reconstruction.svg)

For large rooms, the tiled engine partitions a metric region on a common lattice. Each core uses a four-voxel computational halo by default. Frames outside the region's conservative frustum are skipped. Triangle centroids assign ownership to one core, limiting duplicated geometry. This is not a guaranteed crack-free or welded mesh.

Each completed tile is written independently, with a SHA-256 checksum and explicit source/configuration fingerprint. Restarting with unchanged settings reuses verified results. The prototype supports at most 10,000 tiles per reconstruction and indexes at most 100,000 eligible frames. Only one dense TSDF tile is allocated at a time; the frame index and temporary mesh allocations still consume memory.

```bash
python -m scanmerge3d.tiles ~/ScanMergeWorkspace/captures/A.scanmerge \
  --bounds -4 -1 -5 4 3 2 --voxel-mm 20 --tile-cells 96 \
  --output ~/ScanMergeWorkspace/tiles/workshop
```

For multiple sessions add `--network PATH/network.json` and provide all relevant capture paths. The above coordinates are examples. At 20 mm, a 96-cell tile core spans 1.92 m on each axis. A full core with four-cell halo contains 105³ sample positions; the two float32 TSDF arrays require approximately 8.8 MiB before temporary arrays and mesh extraction.

![View-dependent LOD streaming](docs/images/streaming-lod.svg)

The LOD exporter preserves original geometry as LOD 0. Approximate interior clustering at 2×, 4× and 8× voxel spacing creates smaller levels when triangle counts decrease. A boundary band retains source vertices. These approximations are for visualization, not measurement; vertex displacement is not a full surface-error bound.

```bash
python -m scanmerge3d.lod ~/ScanMergeWorkspace/tiles/workshop \
  ~/ScanMergeWorkspace/scenes/workshop \
  --building MKA --floor Ground --room Workshop
```

Load the catalogue in Studio. The local WebGL2 renderer selects visible tiles, chooses levels using projected screen size and releases nonselected buffers. Limits: 32 selected tiles, 32 MiB per asset, 128 MiB geometry buffers and one concurrent tile request. These are not total browser RAM limits. Views may omit tiles when over budget.

See [tiled reconstruction](docs/TILED_RECONSTRUCTION.md) and [scene streaming](docs/SCENE_STREAMING.md).

## High-detail objects and composition

![Independent machine photogrammetry and reviewed placement](docs/images/object-composer.svg)

Use room LiDAR for spatial context and separate original high-resolution stills for historic machines. Photograph stationary objects from multiple elevations with generous overlap, diffuse light and constant appearance. Preserve originals without recompression. Dark and reflective machine parts may remain incomplete; do not apply sprays or alter historic surfaces without conservation approval.

The optional native RealityKit worker produces textured USDZ models using preview, medium, full or raw detail profiles. Actual performance and supported devices must be verified on Mac.

```bash
cd apps/macos-objectcapture
swift build -c release
.build/release/scanmerge-objectcapture --check
.build/release/scanmerge-objectcapture /path/to/photos /path/to/machine.usdz full
cd ../..
```

Or start Studio with the worker and put each machine's photos into a separate directory under `photos/`:

```bash
python -m scanmerge3d.studio ~/ScanMergeWorkspace \
  --objectcapture-worker "$PWD/apps/macos-objectcapture/.build/release/scanmerge-objectcapture"
```

**Placement and catalogue.** Photogrammetry has its own coordinate system. Supply at least four noncoplanar control landmarks and three disjoint withheld checkpoints in a landmark JSON file. Fit a proper-rotation Sim(3) transformation, validate the independent residuals, and explicitly review the result. The default error gate is 15 mm; it does not certify surveyed accuracy. The `--metric` option locks scale to one only when source units are verified.

```bash
python -m scanmerge3d.placement machine.usdz landmarks.json --output machine-placement.json
python -m scanmerge3d.assets ~/ScanMergeWorkspace machine.usdz landmarks.json \
  --review-note "Checked reference measurements and machine surfaces"
```

Every published object version has an inventory-compatible ID, unique version, reference capture UUID, model checksum, exact landmarks, transformation, checkpoint diagnostics and review note. Previous versions remain unchanged.

**Scene Composer.** The derivative composer validates the exact reference capture UUID and asset hashes, copies the selected versions, and optionally removes room triangles strictly inside a reviewed oriented bounding box. Crossing triangles remain, and an incorrect mask can remove valid surfaces. Review masks carefully. The source geometry is immutable.

```bash
python -m scanmerge3d.compose ~/ScanMergeWorkspace \
  ~/ScanMergeWorkspace/tiles/workshop composition-spec.json \
  ~/ScanMergeWorkspace/compositions/workshop-v1
```

The output is a composition manifest plus independent PLY room tiles and GLB/USDZ object copies. It is not a unified mesh. Combined textured object rendering, interactive landmark selection and mask editing are pending.

See [Object Capture](docs/OBJECT_CAPTURE.md) and [Scene Composer](docs/SCENE_COMPOSER.md) for complete input definitions.

## Photographic appearance

![RGB projection and observed vertex colors](docs/images/photographic-appearance.svg)

The photographic appearance module uses the original calibrated RGB frames to color the room mesh. It verifies source pose/depth fingerprints, projects vertices into camera images, requires four neighbouring high-confidence depth samples to agree within the configured tolerance (30 mm by default), and ranks candidates using depth agreement, distance, unsigned normal angle and sharpness metadata. Color is sampled bilinearly in linear RGB.

Unobserved vertices remain neutral gray. Per-vertex frame-index sidecars distinguish these from observed colors and preserve provenance. The GLB contains normalized linear RGBA8 `COLOR_0`; Studio converts it to display sRGB. Geometry-only mode remains available.

```bash
python -m scanmerge3d.appearance \
  ~/ScanMergeWorkspace/tiles/workshop \
  ~/ScanMergeWorkspace/scenes/workshop-color \
  ~/ScanMergeWorkspace/captures/A.scanmerge \
  --building MKA --floor Ground --room Workshop
```

The current implementation exports LOD 0 only for colored scenes. Vertex color resolution depends on mesh density. This is **not UV texture baking**. Exposure harmonization, texture seams, tag removal, full mesh visibility and high-resolution 2K/4K/8K atlases are planned. See [appearance](docs/APPEARANCE.md).

## Export formats

| Format | Implemented use |
| --- | --- |
| PDF + JSON | Printable marker sheets and registry |
| Binary PLY | RGB point clouds and triangular room geometry |
| GLB 2.0 | Independent untextured or vertex-colored tiles |
| USDZ | Optional RealityKit object reconstruction; hardware validation pending |
| JSON / NPY | Capture metadata, transformations, quality, scene manifests and color provenance |
| 3D Tiles 1.1 structure | Experimental full-resolution room hierarchy, local Cartesian Z-up |

```bash
python -m scanmerge3d.ogc_tiles ~/ScanMergeWorkspace/scenes/workshop \
  ~/ScanMergeWorkspace/exports/workshop-3dtiles
```

The experimental 3D Tiles exporter copies verified LOD 0 GLBs, builds spatial bounds and a binary hierarchy, converts reference Y-up bounds to Z-up, and keeps glTF content in its expected Y-up frame. It has no georeferencing, internal substitute LOD geometry, machine composition or external conformance validation. The internal TSDF `tileset.json` is a private ScanMerge format, not OGC 3D Tiles.

E57, LAS/LAZ, OBJ, STL and a unified museum export are future work, not implemented exporters. See [experimental OGC export](docs/OGC_TILES.md).

## Workspace and provenance

Keep actual captures and museum data outside the repository:

```text
ScanMergeWorkspace/
├── captures/
│   ├── .incoming/                  # Unpublished transfer staging
│   └── UUID.scanmerge/
│       ├── manifest.json
│       └── segment_000000/
│           └── frame_00000000/
│               ├── frame.json
│               ├── rgb.jpg
│               ├── depth.f32le      # LiDAR only
│               ├── confidence.u8    # LiDAR only
│               └── apriltags.json
├── plans/                          # Original DXF reference drawings
├── photos/                         # Original machine photographs
├── markers.sqlite3                 # Measured marker registry
├── results/                        # Session alignment and job diagnostics
├── tiles/                          # Resumable TSDF tiles and manifests
├── scenes/                         # GLB streaming catalogues
├── objects/OBJECT_ID/VERSION/       # Reviewed, versioned models
├── compositions/                   # Masked derivatives, not originals
└── exports/                        # Experimental interchange packages
```

Directories for CLI exports are created when needed. Legacy v1 captures store frames directly under the session root. Each reconstruction uses explicit reference transforms in meters, and derived artefacts preserve source identifiers and checksums where implemented. A checksum establishes integrity, not survey accuracy. Back up originals and maintain independent provenance; do not commit scans, floor plans, personal data, private certificates or credentials to this public repository.

## Testing and field validation

At commit `ee807fc`, both push and PR checks completed successfully on Python 3.12: **52 passed**. The suite covers AprilTag sheets and registration, capture triangulation and layout, point clouds, registry, CAD, Studio routes, network graph, TSDF, ICP, placement, asset versions, transfer protocol, quality reports, tiled resume, GLB/LOD, composition, OGC structure and vertex colors. The pure Swift policy additionally passed 12 synthetic checks independently of ARKit.

```bash
python -m pip install -e '.[test,studio,fusion]'
python -m pytest -q
bash apps/ios/test-policy.sh
```

The passing CI run still emitted dependency deprecation warnings, including GitHub Actions' Node.js 20 warning; the warnings are not failing Python tests. Native builds, actual device transfer, camera/depth alignment, Apple Object Capture and external viewer/validator compatibility remain unverified.

**Field acceptance before museum-wide acquisition:** start with two connected rooms, a doorway, 20-30 stable markers, six independent sessions and one representative printing machine. Compare independent laser distance measurements and withheld checkpoints, repeat across the available LiDAR devices, inspect dark/reflective surfaces and record coverage, drift, texture quality, RAM and disk use. The 15 mm residual gate, voxel sizes and control thresholds are engineering defaults, not accuracy guarantees.

A practical setup includes a laser distance meter, rigid marker boards or stands, a measured scale bar, diffuse illumination, a color chart and external SSD storage. Consider an independently surveyed control network for demanding absolute building accuracy. No destructive preparation of museum artefacts.

See [quality assurance](docs/QUALITY_ASSURANCE.md) and [benchmarks](docs/BENCHMARKS.md).

## Roadmap

The next priority is to convert the working feasibility modules into a repeatable, field-validated workflow:

- Native iOS and macOS build/CI validation; physical capture, transfer and calibration tests.
- Graphical AprilTag overlay, Bonjour pairing, background/resumable transfer improvements and synchronized high-resolution still capture.
- Surveyed CAD-to-3D calibration, camera-level bundle adjustment and independent uncertainty estimates.
- Faster sparse/out-of-core fusion, seam welding, higher-quality simplification and full-resolution spatial indexing.
- High-resolution UV atlases, exposure harmonization, texture seam handling and recorded-photo provenance.
- Interactive machine landmark placement, reviewed masks, combined textured scene rendering and first-person navigation.
- Building/floor/room/object hierarchy and optional museum inventory integration.
- Standards-validated 3D Tiles, object-inclusive exports and additional interchange formats.

The full initial product specification is preserved in [prompt](prompt). Engineering guidance is in [AGENTS.md](AGENTS.md).

## Technical documentation

| Area | Document |
| --- | --- |
| Architecture | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Formats | [DATA_FORMAT.md](docs/DATA_FORMAT.md), [CAPTURE_V1.md](docs/CAPTURE_V1.md), [CAPTURE_V2.md](docs/CAPTURE_V2.md) |
| Acquisition | [NATIVE_APRILTAG.md](docs/NATIVE_APRILTAG.md), [INTELLIGENT_CAPTURE.md](docs/INTELLIGENT_CAPTURE.md), [TRANSFER.md](docs/TRANSFER.md) |
| Survey and registration | [CALIBRATION.md](docs/CALIBRATION.md), [NETWORK.md](docs/NETWORK.md), [REFINEMENT.md](docs/REFINEMENT.md) |
| Studio | [STUDIO.md](docs/STUDIO.md), [CAD_VIEWER.md](docs/CAD_VIEWER.md) |
| Reconstruction | [FUSION.md](docs/FUSION.md), [TILED_RECONSTRUCTION.md](docs/TILED_RECONSTRUCTION.md), [SCENE_STREAMING.md](docs/SCENE_STREAMING.md) |
| Objects | [OBJECT_CAPTURE.md](docs/OBJECT_CAPTURE.md), [SCENE_COMPOSER.md](docs/SCENE_COMPOSER.md) |
| Appearance and export | [APPEARANCE.md](docs/APPEARANCE.md), [OGC_TILES.md](docs/OGC_TILES.md) |
| Validation | [QUALITY_ASSURANCE.md](docs/QUALITY_ASSURANCE.md), [BENCHMARKS.md](docs/BENCHMARKS.md) |

---

ScanMerge3D is under active development for cultural heritage documentation. Preserve evidence, measure independently, and never confuse reconstruction detail with verified physical accuracy.
