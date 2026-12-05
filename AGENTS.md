# ScanMerge3D engineering contract

Read the original prompt and docs before implementation.
- Native SwiftUI/ARKit iOS capture only; no PWA/browser capture.
- AprilTag 36h11 only in the initial survey network; no QR or ArUco marker family.
- Apple Silicon Mac processes data locally; no mandatory cloud or NVIDIA dependency.
- Use metric SE(3), double precision, explicit coordinate conventions. Do not rescale LiDAR scans.
- Source captures are immutable, segmented and stored on disk; never accumulate a whole museum mesh on the phone.
- Distinguish storage segments from tracking sessions. Track coordinate resets.
- Preserve original photos, depth, camera intrinsics and timestamped poses; never invent measurements.
- Build a scene hierarchy with independent room and machine geometry and spatial streaming.
- CAD drawings are uncertain priors unless surveyed.
- Do not use registration residuals as independent absolute accuracy.
- Test geometry with synthetic fixtures and physical independent checkpoints.
- Protect heritage surfaces; no stickers or coatings on historical objects without approval.
- Never commit actual museum captures or floor plans to the public repository.
- Run python -m pytest -q before claiming Python tests passed.
- iOS, Apple Silicon and field acceptance require separate real-device verification.
