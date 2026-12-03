# Native tag36h11 acquisition

The iOS build requires the pinned AprilTag 3.4.5 source dependency. Run `bash prepare-apriltag.sh` from apps/ios before XcodeGen. The script checks the exact upstream Git commit, copies C sources and license into an ignored vendor directory. No browser capture or alternative tag family.

A small C wrapper owns the detector and tag family. It copies the camera luminance plane with its actual stride and detects native tag36h11 markers on the existing serial writer, using at most one retained frame. The scan UI shows tag IDs from the latest committed frame and the unique IDs seen during the session. This is sampled live feedback, not full camera-frame-rate overlay. Each frame includes apriltags.json with native corner order, IDs, center, Hamming and decision margin. The existing Mac extraction deliberately continues using its own OpenCV observations; the native corner ordering and pixel orientation must be tested with physical rotated tags before mixing libraries. Transfer supports the optional file.

Current limitations: no graphical corner overlay, no high-resolution still API, no detection between committed frames, no native pose estimate, no coverage guarantee. A native detector error currently stops acquisition to avoid silently missing observations. C/Swift compilation and real iPhone validation remain pending.
