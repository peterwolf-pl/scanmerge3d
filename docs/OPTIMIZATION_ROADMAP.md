# Engineering upgrade: implementation and acceptance gates

Base: `cb6f41e11f6f30e503215872c119e3d55965cf4a` (origin/main). Starting checkout `bac7cac` has the identical Git tree `42e5d71b38cb139b9b56835b068cc1afc8a48af9`. Phase branch: `optimization/phase-1-stability`. Keep each phase reviewable in its own PR. Do not change archival captures or rescale LiDAR.

## Baseline and existing capabilities

- [x] Inspected the original `prompt`, engineering contract, architecture, existing implementations and synthetic suite. Existing native AprilTag 36h11 bridge, capture policy/segmentation and room guidance, tiled CPU/Metal fusion, submap BA, network checkpoints, UV textures, secure transfer, CAD and composition are extension points, not greenfield features.
- [x] Baseline editable installation with test, Studio and fusion dependencies. M2 MacBook Air, 16 GiB, macOS 27.2.1 arm64, Python 3.12.16: `python -m pytest -q`: 130 passed, 101 warnings, 14.23 s; `/usr/bin/time -l` 14.57 s wall, peak RSS 1,103,691,776 bytes (main process, not aggregate GPU use). Native iOS policy/coverage/orbit/guidance checks passed on macOS.
- [x] Baseline worker retained 100 independent synthetic 256×192 constant depth/confidence rasters. Worker RSS (`ps -o rss=` KiB) after 1/50/100 synchronous registrations: 12,512 / 37,888 / 63,728; wall 0.0494 s including sampling. Existing release worker on Apple M2. RSS is not Metal allocation or an accuracy measure.

## Checklist

- [x] **Phase 1 / P0:** bounded Metal working set, resource-aware policies, protocol deadlines, restart and traceable fallback; fail-closed BA acceptance across entry points; bounded iOS tag tracking and detection; native builds and CI. Preserve last accepted results. Compare synthetic geometry against CPU reference.
  - **1.1 Metal GPU memory management (implemented, compiled, M2 hardware-executed on synthetic data):** `ScanMergeMetalTSDF` v2 (`apps/macos-tsdf`) + `fusion_metal.py` + `tiles.py` implement `Automatic`/`Conservative`/`Balanced`/`Performance`/`Custom` policies, `MTLDevice.recommendedMaxWorkingSetSize` + runtime VM pressure limits, LRU frame cache, multi-batch continuation, request deadlines, safe worker restart, and non-mixed CPU fallback with per-tile provenance. Measured on M2 MacBook Air (16 GiB, 100 synthetic 256×192 depth/conf frames): `Custom 4 MiB` worker RSS 1/50/100 frames = `12,608 / 16,320 / 16,320` KiB (`84` evictions, `peak_frames = 16`, `peak_resource_bytes = 4,046,848 <= 4,194,304`, wall `0.0819 s`) vs baseline unbounded `12,512 / 37,888 / 63,728` KiB; `Automatic` = `12,576 / 24,480 / 36,560` KiB (wall `0.0782 s`).
  - **1.2 Bundle Adjustment validation (implemented, synthetically tested):** `refinement_gate.py`, `submap_ba.py`, `network.py`, `studio.py`, `tiles.py` enforce fail-closed validation (convergence, finite metric SE(3), non-collinear tag gauge connectivity, positive depth, non-worsening reprojection/ICP/checkpoint metrics, bounded pivot corrections, SHA-256 `submap_acceptance` digest) across standard network, strict merge, incremental extension, single-session reconstruction, and saved-job loading, retaining rejected proposals and diagnostics.
  - **1.3 iOS capture optimization (implemented, host-side Swift + C bridge tested; iOS SDK build requires Xcode):** `TagReadinessTracker.swift` (bounded incremental per-marker readiness), `TagFrameScheduling.swift` (`TagFrameGate` duplicate suppression/epoch invalidation + `TagDisplayThrottle`), `AprilTagBridge.c`/`.h` + `NativeAprilTagDetector.swift` (reusable luma scratch buffer, unlock before C detection), integrated in `CaptureController.swift`. `bash apps/ios/test-policy.sh` passes including 5,000-frame × 10-marker regression (`5.40 ms`) and `AprilTagBridge` C reuse checks.
  - **Verification & host limitation:** `python -m pytest -q`: `149 passed` (13.93 s); `bash apps/macos-tsdf/build.sh` and `bash apps/macos-objectcapture/build.sh` succeed; `.github/workflows/python-tests.yml` updated for Python 3.11–3.13 + Ubuntu/macOS-26 + native Xcode builds. `apps/macos-app/build.sh`, `apps/macos-app/test-preview.sh`, and `apps/ios` `xcodebuild` require full Xcode (`SwiftUIMacros` plugin and iOS SDK are absent on this CommandLineTools-only host).
- [ ] **Field gate before Phase 2:** verify Phase 1 on a physical iPhone 15 Pro and MacBook M2. Record device/OS, build, observations and independent measurements. Compilation and synthetic results cannot satisfy this gate.
- [ ] **Phase 2:** versioned capture/device/reconstruction/AprilTag settings, operator profiles and original measurement manifests.
- [ ] **Phase 3:** adaptive native detection, uncertainty/quality diagnostics and graphical network with withheld checkpoints.
- [ ] **Phase 4:** surface-region observations, expected versus unknown coverage, geometry-driven next view and resumable completion review.
- [ ] **Phase 5:** conservative indexes, optional sparse TSDF against dense reference, profiles, calibrated estimates and tile integrity.
- [ ] **Phase 6:** hierarchical submap optimization, CAD controls vs withheld checks, independent measurement workspace.
- [ ] **Phase 7:** bounded block texture baking, explicit archival/prefer/strict masking, quality and visualization compression.
- [ ] **Phase 8:** native Studio diagnostics, persistent transactional jobs and interactive inspection.
- [ ] **Phase 9:** versioned museum scene hierarchy, streamed layers and optional read-only inventory adapter (no assumed API).
- [ ] **Phase 10:** secure discovery, retry, verified resumable imports and explicit backup workflows.
- [ ] **Phase 11:** independently validated exports and streaming; photorealistic experiments only after metric pipeline stability.
- [ ] **Phase 12:** cross-platform CI, regression/benchmark suite, machine-readable results and two-room independent field validation. Start compilation checks in P0; extend tests and docs with each phase.

Report separately: implemented, synthetic pass, native compilation, hardware execution, and independent field validation. Targets (e.g. 10–30 mm) are not measured accuracy. No Phase 2 implementation before the field gate.
