# Native feasibility capture contract v1

The iOS application writes one directory per independent ARKit tracking session. It does not keep a dense mesh in memory. An ARKit interruption ends capture; a new session starts a new coordinate frame.

manifest.json records session UUID, label, creation date, device model string, OS, LiDAR support, state, final frame count and stop reason. A recording/partial manifest can be recovered by scanning committed frame directories; hidden .tmp directories are incomplete.

Each frame_00000000 directory is committed by rename only after all files have been written:
- rgb.jpg: sRGB JPEG from the ARKit capturedImage buffer without intentional orientation rotation or resizing; verify orientation with physical test before production.
- frame.json: index, ARKit monotonic timestamp in seconds, image dimensions, intrinsics K (3x3 row-major), T_arkit_camera (4x4 row-major camera-to-session pose), tracking state and optional raster descriptors.
- depth.f32le: tightly packed row-major Float32 scene depth in meters, little-endian, no row padding. NaN/invalid values preserved.
- confidence.u8: tightly packed row-major confidence values, no row padding.

The raw ARKit frame is right-handed Y-up; camera looks along negative Z, X right, Y up. For OpenCV projection, use diag(1,-1,-1,1) times inverse(T_arkit_camera). The Python extractor outputs tag corners in the original ARKit session frame, in meters; no implicit building axis conversion. Tag ordering is OpenCV detector canonical corner order. Use the same detector for each scan until an independently validated native AprilTag adapter exists.

On Mac, edit a copy of the marker registry and populate measured_size_m for each physically measured black border. Run:

```bash
python -m scanmerge3d.capture /path/to/session.scanmerge measured-markers.json --output session-corners.json
scanmerge3d align second-corners.json first-corners.json --output alignment.json
```

Extraction needs three views with baseline >= 80 mm, parallax >= 2 degrees and max reprojection error <= 3 pixels by default. It checks reconstructed tag size and diagonals. These experimental gates are not accuracy guarantees. It uses strict rejection, not robust multi-view bundle adjustment. Exit code 2 means fewer than three accepted tags; inspect diagnostics. No native marker overlay yet.

Known limitations: fixed capture cadence, no per-frame checksum, no high-resolution photo API, no network transfer, no depth fusion, no global optimization, no independent control-point validation. JPEG and native camera coordinate alignment require physical verification. Do not use this prototype as an archival survey system until these gates pass.

## Streaming depth preview

The pointcloud module produces binary little-endian PLY files with metric XYZ and RGB. It samples every second depth pixel by default, accepts confidence level 2 by default, rejects invalid depth and applies the camera-to-session transform. An optional alignment JSON applies T_target_source to every point. It streams frame-sized batches to a temporary binary spool, then writes a final PLY with the correct vertex count. It requires sufficient free disk space for both spool and output. It does not merge duplicate points, optimize the trajectory or fuse depth. It relies on the documented sceneDepth alignment to RGB; physical calibration and orientation validation remain required.
