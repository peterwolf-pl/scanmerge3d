# Independent high-resolution machine assets

Native macOS photogrammetry is available as an optional SwiftPM worker, not a browser or cloud service. Capture original high-resolution still photographs with the native iPhone Camera app, DSLR or mirrorless camera; import files without recompression into a dedicated image directory per object. The in-app ARKit recorder remains a separate source of geometry and positioning. No synchronized high-resolution still capture is implemented yet.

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

Build the worker in apps/macos-objectcapture using SwiftPM, then run Studio with the path to the executable:

```bash
python -m scanmerge3d.studio ~/ScanMergeWorkspace --objectcapture-worker "$PWD/apps/macos-objectcapture/.build/release/scanmerge-objectcapture"
```

Put each object's original image set in its own folder under the workspace photos directory. Select folder and detail in the Studio, start the native job, then download the USDZ model and JSONL diagnostic log. Jobs share the existing single-worker processing queue. The worker path is a server startup setting, not remotely supplied by the browser. Output remains in the workspace results directory. No browser camera, external cloud, or automatic alignment. This UI does not yet support interactive landmark selection, model masking or persistent reconstruction job history.

## Immutable reviewed object catalogue

After checking the model and independently measured landmarks, publish a version with a meaningful manual review note:

```bash
python -m scanmerge3d.assets ~/ScanMergeWorkspace machine.usdz landmarks.json --review-note "Checked reference measurements and visible machine surfaces"
```

This copies the self-contained USDZ or GLB, stores the precise landmark input, checksums, transform, checkpoint diagnostics and reference session UUID under objects/OBJECT_ID/VERSION. The CLI recomputes placement and refuses failed gates. Each version has a new UUID and never replaces an existing version. Studio lists published versions across restarts. This is a local metadata catalogue, not a geometry compositor. The original room model is not masked or modified. The catalogue currently trusts local file formats by extension and does not parse the model archive; no claim of validated asset topology is made.
