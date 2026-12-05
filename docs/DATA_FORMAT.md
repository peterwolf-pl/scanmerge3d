# Coordinate and initial observation contract

All 3D positions are right-handed Cartesian coordinates in meters. A transformation T_A_B maps a point in frame B to frame A, using column homogeneous vectors. Matrices are serialized row-major as nested JSON arrays. Python row-vector batches use p @ R.T + t. Building frame convention: X and Y in the floor plane, Z upward. ARKit and OpenCV adapters must explicitly convert their own conventions. The initial camera projection adapter is implemented in capture.py; it retains the local ARKit Y-up session frame and does not yet map it to the building Z-up frame.

## Pairwise registration input (phase 0)

Two JSON files with shape:

```json
{
  "units": "m",
  "family": "tag36h11",
  "corners": {
    "0": [[0,0,0],[0.075,0,0],[0.075,0.075,0],[0,0.075,0]]
  }
}
```

This example shows a single tag; default alignment requires at least three consistent shared IDs. Keys are decimal tag ID strings. Each corner is a 3D position in the file's local scan coordinate system. Order must follow the same physical corners in both files, e.g. top-left, top-right, bottom-right, bottom-left as seen on the canonical upright printed marker. A future detector adapter must verify and normalize the library's corner ordering using rotated test images. Do not feed unordered corners, pixel coordinates or different tag sizes.

Output includes T_target_source, inlier and rejected IDs, per-tag RMSE and inlier RMSE in meters. Pairwise registration does not estimate a scale or covariance. It cannot resolve globally ambiguous correspondences.

## Marker sheet
The associated JSON contains family, metric nominal size and nullable measured size per tag. It is not yet a global registry. Verify actual black-border width and do not duplicate IDs on multiple active sheets.

## Future scan package
Use a versioned immutable manifest, device calibration, timestamps, camera transforms, RGB originals, depth and confidence, ordered 2D detections, tracking state, checksums and explicit session/segment IDs. Specify exact binary layouts and test on devices before freezing the schema.

The native prototype format is now specified in CAPTURE_V1.md. It is experimental, not a frozen archival schema.
