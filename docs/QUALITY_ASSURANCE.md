# Quality gates

Current automated tests check generated marker decoding, label PDF and registry creation, rejection of out-of-range IDs, duplicate sheet IDs and overwrites, recovery of a known rigid transform despite one bad tag, and rejection of insufficient or grossly scaled correspondences.

The default 15 mm tag RMSE gate is provisional. Registration residual is not absolute accuracy. The initial consensus algorithm requires at least three tags by default; it does not yet estimate uncertainty, enforce spatial distribution, compare competing hypotheses or optimize loop closures.

Field gate: independently measure dimensions and checkpoints, repeat scan sessions across devices, report errors per room and machine, and reject disconnected or ambiguous geometry. Never claim millimeter accuracy based on synthetic tests.

Native capture continuation adds synthetic tests for camera projection/triangulation, insufficient baseline, invalid rigid poses, reconstructed marker size and depth back-projection. Before field use, verify raw camera pixel orientation, depth/RGB alignment, timestamp consistency, marker corner ordering, session boundaries, thermal behavior, free space and crash recovery on each physical device. No iOS test results are claimed.

## Two-Room Independent Field Validation Protocol (Phase 12)

Before promoting the system to museum production survey use, execute and pass the two-room independent validation gate implemented in `src/scanmerge3d/field_validation.py` (`python -m scanmerge3d field-validate --template` / `POST /api/validation/two-room`):

1. **Connected rooms & non-destructive survey:** Scan at least 2 connected museum rooms (`room_a`, `room_b`) plus connecting doorway/corridor with AprilTag 36h11 markers only (no QR/ArUco, no stickers/coatings on historic objects).
2. **Repeatability across devices:** Record overlapping sessions/checkpoints on physical mobile devices and check `max_cross_device_delta_m <= 0.020 m`.
3. **Doorway & level closure:** Verify independent doorway span and floor-step continuity (`max_doorway_closure_error_m <= 0.025 m`).
4. **Independent accuracy vs in-sample residuals:** Collect at least 4 withheld checkpoints (`is_checkpoint=True`, excluded from registration & BA) and at least 4 independent laser distance / scale bar / machine dimension checks (`RMSE <= 0.030 m`). Bundle-adjustment and tag residuals are reported separately and never substitute for independent accuracy.
5. **Fail-closed gate:** `evaluate_two_room_validation` requires `hardware_verified=True`, `synthetic_only=False`, non-empty `operator`, and all visual heritage-protection checks (`non_destructive_heritage_surface_verified`, `apriltag_36h11_no_qr_aruco_verified`, `no_cad_unverified_substitution`, `ceiling_floor_doorway_seam_checked`).
