# Independent high-resolution machine assets

Native macOS photogrammetry runs in an optional SwiftPM worker, not in a browser or cloud service. In [ScanMergeCapture 2.0](../apps/ios/README.md), choose **Object photos** before recording. The app requests a high-resolution ARKit frame when supported and indicates when it uses a video frame instead. Export the complete take through Files or Finder and keep it as the archive. Choose the folder containing `take.json` in native Mac Studio’s **Object Photos / USDZ → Import iOS Object Take…**. You do not need to rearrange files or upload them to the room receiver. The room LiDAR package is separate. You can also import original photographs from the iPhone Camera app, a DSLR, or a mirrorless camera without recompression.

Capture the stationary machine from several elevations with high overlap, diffuse light and constant appearance. Preserve all originals and avoid changing mechanical parts or lighting during a series. Do not apply coating or adhesive to historical surfaces. Capture an independent metric scale and stable landmark locations, including freestanding tags if visible in both datasets. Small, dark or specular parts may remain missing; inspect the reconstruction rather than inventing surfaces.

The worker provides preview, medium, full and raw USDZ. Apple Object Capture creates texture maps as part of model generation; no separate ScanMerge texture baker exists yet. High detail can demand substantial RAM and disk. Downsampling and skipped images appear as warnings; review them.

## Placement

A photogrammetric model has its own coordinate frame. Do not apply a LiDAR session transform to it directly. Identify actual matching 3D points in the USDZ/model coordinate frame and in the registered reference cloud. Source model points must include all root/node transforms and use a consistent right-handed frame. Use four or more well-spread, noncoplanar control landmarks and three or more independent checkpoints excluded from fitting. Prefer independently measured checkpoints, not merely points from the same reconstruction.

Create landmarks.json:
```json
{
  "object_id": "inventory-id",
  "reference_session": "reference-session.scanmerge",
  "controls": [
    {"id":"control-1","model_xyz":[0,0,0],"reference_xyz_m":[1,2,3]}
  ],
  "checkpoints": [
    {"id":"check-1","model_xyz":[0.5,0.2,0.1],"reference_xyz_m":[1.5,2.2,3.1]}
  ]
}
```
The short example is illustrative and intentionally incomplete; add enough distinct landmarks to meet the fit requirements.

```bash
python -m scanmerge3d.placement machine.usdz landmarks.json --output machine-placement.json
```

The result contains scale, a proper-rotation similarity matrix, control residuals, withheld checkpoint residuals, asset checksum and reference ID. Default error gate: 15 mm. This is a review-only proposal; no deformation or automatic replacement of LiDAR geometry. Use --metric only when the model's numeric units are independently confirmed to be meters. Never rescale a metric LiDAR scan. Coordinates are not automatically derived from AprilTags or Apple camera poses. A future adapter must validate model-to-pose frame semantics before doing so.

A future scene compositor will consume the placement record, display a separate object asset and let the operator mask only the lower-resolution room representation of that object. The archival room scan and photo model must remain independent. The current module does not perform that masking or rendering.

## Studio integration

Build the native worker (e.g. `bash apps/macos-objectcapture/build.sh` in the repository root, using a compatible macOS SDK), then start/restart Studio. The backend auto-detects the repository’s release worker at startup or accepts an explicit executable:

```bash
python -m scanmerge3d.studio ~/ScanMergeWorkspace --objectcapture-worker "$PWD/apps/macos-objectcapture/.build/release/scanmerge-objectcapture"
```

**Native Mac Studio:** Import a complete iOS take into the displayed active backend workspace, not necessarily the sidebar folder. Local import stages all regular files (no symlinks), verifies SHA-256 copies, validates committed image references, dimensions, sidecars and raster byte sizes, then publishes `object-takes/<uuid>/{source/,summary.json,sha256.json}` together. Duplicate UUIDs are rejected, not merged or replaced. A crashed import may leave an unpublished `.import-*` directory; do not remove it while an import is active. The archive has no separate copy in `photos/`. Select an imported take or a legacy folder, review state and actual image count, choose quality and run. The job verifies the archived file checksums before invoking the worker on `source/photos/<uuid>/`. Even ≥20 images is no guarantee of successful reconstruction. Open the reported job USDZ; see `objectcapture.jsonl` beside it for diagnostics.

**Web Studio:** The existing photo workflow selects an already-flat folder in `<active workspace>/photos/` (iPhone Camera, DSLR or other originals). Select folder and detail, start the job, then download the USDZ model and JSONL diagnostic log. Whole-take import and archived-take selection are native Mac features. Jobs share the existing single-worker processing queue. The worker path is a server startup setting, not remotely supplied by the browser. Output remains in the workspace results directory. No browser camera, external cloud, or automatic alignment. This UI does not yet support interactive landmark selection, model masking or persistent reconstruction job history.

## Immutable reviewed object catalogue

After checking the model and independently measured landmarks, publish a version with a meaningful manual review note:

```bash
python -m scanmerge3d.assets ~/ScanMergeWorkspace machine.usdz landmarks.json --review-note "Checked reference measurements and visible machine surfaces"
```

This copies the self-contained USDZ or GLB, stores the precise landmark input, checksums, transform, checkpoint diagnostics and reference session UUID under objects/OBJECT_ID/VERSION. The CLI recomputes placement and refuses failed gates. Each version has a new UUID and never replaces an existing version. Studio lists published versions across restarts. This is a local metadata catalogue, not a geometry compositor. The original room model is not masked or modified. The catalogue currently trusts local file formats by extension and does not parse the model archive; no claim of validated asset topology is made.
