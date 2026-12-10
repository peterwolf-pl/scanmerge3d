# Native macOS Studio

## Reconstruct an independent object

1. On the iPhone, finish **Object photos** and export the complete take through Files or copy it via Finder. In **Object Photos / USDZ**, check **Active Studio workspace**. The sidebar selects a local browsing folder; it does not switch a running backend.
2. **Import iOS Object Take…** → choose the folder containing `take.json`, `photos/` and `metadata/`, not the JPEG subfolder. Studio uses the local repository’s `.venv` importer. It stages the entire take, verifies copied bytes and publishes it under `object-takes/<uuid>/source/` without changing the source or replacing an existing UUID. Keep separate backups. Partial takes are labeled; uncommitted sidecars do not count as images.
3. Select the input and quality (try **Preview** first), then **Run Object Capture**. Import works without a worker; reconstruction needs supported hardware, a configured native worker, and at least 20 images. Build the [worker and start Studio](../../docs/OBJECT_CAPTURE.md#studio-integration); restart an old backend after updating. Watch the stage, progress and warnings. The worker consumes only the JPEGs, not the archived poses or depth. A completed USDZ appears in the preview; **Open USDZ** opens the exact job result. Inspect the model and `results/<job>/objectcapture.jsonl`. No automatic room placement or metric accuracy claim.
4. Older flat image folders in `<active workspace>/photos/` remain selectable in both native and web Studio. The browser does not import whole iOS takes. Room packages continue to use **Raw LiDAR** or **Merge Captures**.

## Align and merge LiDAR captures

1. Start Local Studio and put complete LiDAR captures in the Studio workspace’s `captures/` directory.
2. In the Mac app, open **Merge Captures** and check **Active Studio workspace**. The sidebar folder picker does not switch an already-running Studio backend. If the intended captures are missing, check the backend workspace and use **Refresh Captures**.
3. Choose an alignment method:
   - **AprilTag (default):** Use 2–100 connected captures and populate the measured AprilTag **tag36h11** registry. **Try conservative refinement** attempts marker-gated ICP for a pair or supported submap refinement for a fresh network; the app reports if it kept the tag alignment instead.
   - **Geometry only (no tags):** Opt in for exactly two captures with substantial overlap on distinctive 3D surfaces. No marker registry is needed. Weak, degenerate or ambiguous alignment can be rejected, particularly on flat or repeated surfaces. The result is not survey-controlled. See [Studio diagnostics and limitations](../../docs/STUDIO.md#native-mac-aligned-ply-merge).

   Explicitly choose the **Reference capture** and click **Align and Merge**.
4. Review the aligned sample (up to 100,000 points across all captures) and select **Download Merged PLY** to download via the default browser. The PLY concatenates the aligned colored depth points in meters in the reference ARKit Y-up frame; it does not deduplicate, fill gaps or fuse surfaces. Originals and per-capture exports are untouched. Results, transforms and filename provenance are saved under `results/<job>/merge/` in the active workspace.

If **Geometry only** reports **No geometrically supported coarse pose; insufficient distinctive overlap**, select **Choose Manual Start Points…**. In the two raw LiDAR previews, Option-click a recognizable feature in **REFERENCE**, then the same physical feature in **MOVING**. Numbered marks show the pairs. Drag or zoom to check your selections, and use **Undo Last Point**, **Reset Points** or **Fit View** as needed. Select a wide triangle with points at least 15 cm apart; 4 or more well-spread pairs are preferable to the minimum of 3. Click **Try Merge from These Pairs**. This only seeds ICP; it cannot force an export or resolve global ambiguity on repeated geometry.

Failed registrations do not publish a merged PLY; tag-assisted and saved-network extension paths are not used. Check overlap and use independent checkpoints before relying on spatial accuracy. Geometry mode requires both the updated native app and an updated, restarted Local Studio backend on the Mac; no iOS update or new Python dependency is needed.

## Preview one capture

In the detail pane, switch from **Object Photos / USDZ** to **Raw LiDAR**, then choose a capture. Drag to orbit, scroll to zoom, and use **Fit View** to reset the camera. **Refresh Captures** reloads the list from local Studio.

Raw LiDAR uses the workspace served by Studio at `http://127.0.0.1:8765`, which may differ from the folder selected in the native sidebar. It lists captures with depth from `GET /api/scans` and loads one bounded, colored sample (up to 100,000 points) from `GET /api/scans/{name}/preview`. The points retain meter coordinates in the capture's ARKit Y-up session frame. If Studio cannot read individual capture packages, expand the diagnostics above the picker for package names and reasons. Readable LiDAR captures remain selectable. This is a read-only point-cloud preview, not a reconstruction, an archival export, or an accuracy check. The browser's **Preview 3D** remains available at the same Studio URL.

Build from the repository root with `bash apps/macos-app/build.sh` (macOS 14+, Apple Silicon). Set `DEVELOPER_DIR` to select an Xcode installation and `BUILD_DIR` to an absolute output directory to avoid replacing an existing build. Build only; the script does not launch or install the app.

Run `bash apps/macos-app/test-preview.sh` for synthetic binary, bounds, and SceneKit camera checks. Add `--render` for a synthetic offscreen color render, or `--studio-smoke` for read-only GETs against an already-running Studio with at least one LiDAR capture. For interactive verification, switch quickly between two captures, orbit and zoom, reset with **Fit View**, then return to the existing USDZ pane.

## Phase 8 Native macOS Studio Sections, Queue & 3D Inspection

- **Main sections (`ScanMergeMacApp.swift`, `WorkspaceSectionsViews.swift`):** Sidebar exposes `Projects`, `Captures`, `AprilTag network`, `Floor plans`, `Registration`, `Reconstruction`, `Objects`, `Textures`, `Scene composition`, `3D Inspector`, `Measurements`, `Diagnostics`, `Exports`, and `Settings`.
- **Diagnostics & persistent SQLite queue (`DiagnosticsAndJobsView.swift`, `StudioBackendClient.swift`):** Displays real host/GPU/memory/storage/pipeline metrics (unavailable metrics shown explicitly as `Unavailable`), persistent job history, stage timings, checkpoint counters, logs, and Pause / Cancel / Resume controls.
- **Interactive 3D inspector (`SceneInspectionView.swift`):** Supports before/after registration toggle, point-cloud and wireframe mesh inspection, camera trajectory and AprilTag anchors, error heatmap / confidence / coverage overlays, interactive 2-point distance and 3-point angle picking, and adjustable horizontal/vertical cross-section clipping planes.
- **Build host note:** Full `.app` linking with `apps/macos-app/build.sh` requires a full Xcode installation (`SwiftUIMacros` plugin); CommandLineTools-only hosts can still typecheck and run standalone Swift tests on the non-macro logic modules (`StudioBackendClient.swift`, `SceneInspectionView.swift` geometry math).
