# Native iOS capture feasibility build

Requires macOS, Xcode with an iOS SDK, a physical ARKit-capable iPhone, and XcodeGen.

```bash
brew install xcodegen
cd apps/ios
bash prepare-apriltag.sh
xcodegen generate
open ScanMergeCapture.xcodeproj
```

Select your development team under Signing & Capabilities, select your physical iPhone and run. Camera permission is required. LiDAR is detected at runtime. Start a new independent scan, move slowly around printed markers and objects, then finish. Export the entire .scanmerge directory from Files or Finder file sharing.

This feasibility build uses camera preview plus RGB/pose/depth/confidence disk recording, not live mesh reconstruction. It stores one in-flight frame and samples at most 2 Hz. Use slow motion with high overlap. Tracking-limited frames are skipped; interruptions end the session. A new scan resets ARKit's frame. Native AprilTag detection now runs on captured frames and stores raw observations. High-resolution still capture, background upload, adaptive keyframes and continuous reconstruction submaps are pending.

No iOS compilation or physical device test has been performed in the development environment. Validate image orientation, depth formats, disk throughput, thermal behavior and camera calibration on both devices before museum capture.

See docs/NATIVE_APRILTAG.md and docs/TRANSFER.md for dependency setup and local transfer.
