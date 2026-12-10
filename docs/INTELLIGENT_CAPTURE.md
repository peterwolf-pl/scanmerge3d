# Intelligent capture (feasibility)

Adaptive mode gates keyframes using measured ARKit motion: minimum interval 0.25 s; 40 mm or 5 degrees of displacement from last committed pose; stationary refresh after 1.5 s; maximum camera speed 0.65 m/s and angular speed 60 deg/s. Velocity is estimated over at least 0.1 s. The actual cadence may be lower due to writer throughput and tracking. A sparse luminance Laplacian variance score rejects low-detail images below 12. This is not a calibrated blur classifier; plain walls, dark surfaces and noise can produce false results. Timed mode samples at 0.5 s and bypasses motion/low-detail gates, while preserving quality measurements. Select mode before capture. Tracking and thermal guards remain.

The same serial worker retains at most one `ARFrame`, measures sharpness, runs native AprilTag 36h11 detection once per frame, then persists accepted frames. Rejected frames do not consume frame IDs. Metadata quality fields are additive in v2. Tag counts are committed observation counts, not guaranteed cross-session overlap, triangulation or pose quality.

- **Bounded capture & AprilTag performance (Phase 1.3):**
  - `TagFrameGate` admits at most one frame to the serial writer, suppresses duplicate or out-of-order ARKit timestamps, and uses epoch invalidation on session reset without prematurely releasing an in-flight writer slot.
  - `AprilTagBridge` reuses a single per-detector scratch luma buffer (`sm_tag_copy_luma`) copied under `.readOnly` `CVPixelBuffer` lock and unlocked before running `apriltag_detector_detect` (`sm_tag_detect`), isolating caller buffers from any AprilTag C mutation.
  - `TagReadinessTracker` updates per-marker observation counts and baseline readiness (`>= 3` saved observations, `>= 0.12 m` camera-center baseline) incrementally in bounded memory (`<= 64` retained samples while unready, freed upon readiness), replacing quadratic per-frame distance loops.
  - `TagDisplayThrottle` coalesces main-queue SwiftUI HUD/overlay updates (`0.25 s` cadence) and flushes immediately at session start/stop boundaries.

Status: host-side Swift policy/readiness/gate/throttle and AprilTag C bridge tests pass via `bash apps/ios/test-policy.sh`; full iOS Xcode compilation and physical LiDAR iPhone verification remain pending.

## Versioned Capture Settings and Profiles (Phase 2)

`CaptureSettings.swift` replaces hardcoded capture constants with a versioned (`schemaVersion = 1`) configuration persisted natively (`Application Support/ScanMergeCapture/capture_profiles_v1.json` + `UserDefaults`), and records the effective `capture_settings` in every session's `manifest.json`:

- **Models:** `CaptureSettings`, `CaptureProfile` (`Building`, `Room`, `Machine`, `Detail`, `Custom` — duplicate, rename, JSON export/import, reset-to-default), `ReconstructionProfile` (voxel, atlas, frame step hints), `DevicePerformanceProfile` (`Low Power`, `Balanced`, `High Throughput`), and `AprilTagDetectionSettings`.
- **Starting presets:** `Building` (500 ms, 100 mm, 10°, 0.60 m/s, 45°/s, 2.0 s, 40 mm voxel, 1024 atlas, step 3), `Room` (250 ms, 40 mm, 5°, 0.35 m/s, 30°/s, 1.5 s, 20 mm voxel, 2048 atlas, step 1), `Machine` (250 ms, 25 mm, 3°, 0.15 m/s, 20°/s, 1.0 s, 10 mm voxel, 2048 atlas, step 1), `Detail` (250 ms, 15 mm, 2°, 0.10 m/s, 15°/s, 1.0 s, 5 mm voxel, 4096 atlas, step 1 — explicitly disclaims sub-sensor LiDAR accuracy), and `Custom`.
- **Advanced controls:** Camera (JPEG quality, RGB quality, min sharpness, rate cap, motion-blur toggle, exposure consistency warnings, high-res ARKit format selection), LiDAR (min confidence, depth bounds & discontinuity filter for derived preview only; raw and/or smoothed depth `smoothed_depth.f32le` + `smoothed_confidence.u8`), Capture management (storage segment duration/frame rollover distinct from optional independent ARKit session duration limit, min free storage + remaining recording time estimate, thermal slowdown/policy, safe termination), and AprilTag 36h11 (`quad_decimate`, preview frequency, decision margin, max Hamming, min observations & baseline, expected size, auto-readiness).

Status: implemented; host-side Swift (`bash apps/ios/test-policy.sh`), iOS Simulator (`xcodebuild`), and Python manifest/quality/transfer/Studio checks (`tests/test_capture_settings.py`) pass. Physical iPhone 15 Pro field validation remains pending.

## Adaptive AprilTag Detector & Per-Marker Quality Scoring (Phase 3.1 & 3.2)

- **Adaptive detector (`AdaptiveAprilTagController.swift`, `NativeAprilTagDetector.swift`):** Supports all four native `tag36h11` decimation profiles — `Energy saving` (`3.0`), `Standard` (`2.0`), `High accuracy` (`1.5`), `Calibration` (`1.0`) — preserving corner order (`apriltag_native_p0_p1_p2_p3`). Switches adaptively from per-frame marker pixel span, decision margin, camera translational/angular speed, detection processing latency, LiDAR distance where available, and thermal state, guarded by multi-frame dwell hysteresis and minimum switch interval to prevent mode thrashing (with immediate `.critical` thermal downgrade to `Energy saving`). Can be toggled via `aprilTag.adaptiveModeSwitching`.
- **On-device & offline marker scoring (`TagReadinessTracker.swift`, `marker_quality.py`, `capture.py`):** Evaluates valid observation count, decision margin, Hamming distance, reprojection error, camera baseline, viewpoint diversity, viewing angle, marker size consistency, spatial distribution, and analytical triangulation uncertainty (`estimated_uncertainty_m`, an analytical baseline-range indicator rather than independent physical survey accuracy).
- **Seven marker statuses:** `Not detected`, `Detected`, `Insufficient observations`, `Weak geometry`, `Ready for registration`, `Rejected`, and `Validated`.

Status: implemented and tested via `bash apps/ios/test-policy.sh` and `tests/test_apriltag_intelligence.py`; physical field validation remains pending.

## Intelligent Capture Guidance, Next Best View & Completion Review (Phase 4)

- **Real Spatial Coverage (4.1 — `CoverageProgress.swift`, `CaptureQuality.swift`, `RoomGuidance.swift`, `RoomOverlayView.swift`, `RoomPlanCapture.swift`):** Each surface region tracks observation count, depth confidence, viewing-angle diversity, camera distance, image sharpness, photographic frame count, and analytical geometric uncertainty (`geometricUncertaintyM`). Completeness requires multi-viewpoint parallax (`>= 12°`, baseline `>= 12–15 cm`) and acceptable depth confidence (`meanConfidence >= 1.0`), never point counts alone. Distinguishes five visualization states: **Green** (sufficiently observed), **Yellow** (weak/incomplete), **Red** (expected RoomPlan/reference surface missing geometry), **Blue** (current active capture region), and **Gray** (unknown/unclassified region such as doorway openings or off-model frontier observations). `RoomPlanSessionModel` also converts captured `CapturedRoom` / `CapturedStructure` scans directly into a local `RoomGeometryModel` (`Use as Capture Guide`).
- **Geometry-Driven Next Best View (4.2 — `NextBestViewAdvisor.swift`, `RoomGuidanceSession.swift`, `CaptureController.swift`):** Recommends `Move left`, `Move right`, `Move closer`, `Move farther away`, `Rotate slowly`, `Scan upper surfaces`, `Scan lower surfaces`, `Capture opposite side`, `Revisit AprilTag #X`, or `Capture insufficiently observed area` strictly from camera pose, surface normals, elevation/distance deficits, observation parallax, and unready marker status (returning `nil` rather than arbitrary directions when complete).
- **Capture Completion Assistant (4.3 — `CaptureCompletionAssistant.swift`, `CaptureController.swift`, `ScanMergeCaptureApp.swift`):** Tapping **Review & Finish** pauses capture into a non-destructive completion sheet showing observed coverage, expected coverage (where loaded), ready and weak markers, estimated multi-view overlap, tracking interruptions, missing surface regions, exact session storage consumption + device free space, and quality summary. Operators can **Resume Scanning (Keep All Data)** — resuming `ARSession` without resetting tracking or discarding committed frames/segments — or **Finalize & Save Scan**.

Status: implemented and verified via `bash apps/ios/test-policy.sh` and Xcode builds; physical LiDAR iPhone field evaluation remains pending.

## Live 3D coverage guide

The large live camera view replaces the top-down coverage tiles. Start/Finish stays visible, with capture settings and detailed diagnostics in Scan options. The controls sit beside the preview in short, wide layouts.

- **Amber — try another angle.** A confidence-2 depth sample from a committed frame marks its measured location in a 10 cm ARKit session cell.
- **Green — well observed by this guide.** A different committed frame must sample the same cell within 6 cm of the first point. The stored camera centers must be at least 12 cm apart, and their rays to the first point must differ by at least 12°. A frame contributes at most one sample per cell. Dwell, in-place turns, and head-on movement along the same ray do not qualify. These thresholds are heuristics, not calibrated acceptance criteria.
- **No mark — unobserved by the guide.** Sparse sampling, low confidence, cell boundaries, and a reached guide limit can all cause blank areas. Blank areas do not prove a surface is missing or even that one exists. Real foreground objects do not occlude the overlay. Green does not establish surface identity, object completeness, or measurement accuracy.

Only measured points are drawn; no gaps are filled. There are at most 50,000 markers in two batches, and cells already recorded can still turn green after new cells stop being admitted. The guide resets for a new tracking session, not at a storage segment boundary. RGB-only capture has no LiDAR overlay. The guide is not exported and does not change saved frames.

Run `bash apps/ios/test-policy.sh` with Swift installed to check capture policy, synthetic luma fixtures, and coverage transitions. Verify alignment, readability, constrained layouts, and long-scan performance on a LiDAR-capable iPhone before field use.

## Mac preflight

Run `python -m scanmerge3d.quality PATH.scanmerge` or select a reference session in Studio and click Inspect selected session. The report counts native marker observations per saved frame, timestamp gaps, depth descriptors, available quality records, and saved low-detail/fast-motion frames (including timed mode). Duplicate marker IDs in one frame are ignored. It does not read all image bytes, prove that three distinct views have parallax, detect all tracking losses, or estimate geometric completeness. Rejected frames are not present in the source package; only their live skip count is shown on iOS. Use offline triangulation and independent checkpoints for actual registration quality.
