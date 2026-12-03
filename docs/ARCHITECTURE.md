# Architecture and staged implementation

## ADR-001: Native capture, offline reconstruction
Accepted. The iPhone captures RGB, depth/confidence, calibration, poses and AprilTag observations to bounded disk segments. A Mac performs reconstruction. A storage segment does not imply a reset of the ARKit coordinate system.

## ADR-002: Reference geometry before dense reconstruction
Accepted. Start with true printed AprilTag 36h11 and pairwise metric registration. The first Python implementation uses OpenCV's AprilTag dictionary (not the ArUco marker family), SVD rigid fitting and deterministic tag-level consensus. It takes already-estimated 3D corners. Do not mistake this for full multi-view pose estimation, ICP, or global optimization.

## ADR-003: Hierarchical geometry
Accepted for future implementation. Independent buildings, floors, rooms, objects and details have their own transforms and versioned source references. Dense master data is separate from streamed visualization geometry.

## Implementation gates
1. Current foundation: marker sheets, observation contract, pairwise registration and synthetic tests.
2. Native iOS capture feasibility: on-device AprilTag 3 detection, calibrated RGB and LiDAR capture, bounded incremental writes, tracking-reset recovery.
3. Multi-view marker reconstruction: estimate metric ordered corners from calibrated images/poses, resolve pose ambiguity, validate against printed dimensions.
4. Mac ingestion and CAD reference editor: checksums, DXF and optional DWG conversion, measured control points, persistent unique tag registry.
5. Register independent real scans and validate with independent checkpoints; only then implement global factor graph, ICP, TSDF and texture reconstruction.
6. Machine photogrammetry, geometry replacement, archival export and tiled viewer.

The repository now contains an XcodeGen native iOS recorder prototype, offline AprilTag multi-view corner extraction, and streaming PLY preview export. The prototype is not yet compiled on iOS or verified against physical captures. Native tag detection, calibration verification and full reconstruction are hardware-gated. See CAPTURE_V1.md. No actual MKA floor plans or scan data should be pushed to the public repo.
