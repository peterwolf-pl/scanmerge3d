# Benchmarks

Initial development environment: Linux, NumPy 2.3.5, OpenCV 4.13.0. Four pytest tests passed locally on synthetic fixtures (0.17 seconds). This is not an Apple Silicon or iPhone benchmark and does not establish museum measurement accuracy.

Pending: native capture throughput, thermal behavior, memory peak, upload integrity, independent checkpoint errors, cross-device repeatability, reconstruction time, geometry completeness, and texture quality on dark/reflective machines.

Phase 0 continuation: five additional synthetic tests were added for camera projection, tag triangulation, metric checks, depth confidence and colored point back-projection. They are not yet verified by a completed test run. GitHub Actions workflow runs for commit 7180c5c completed with failure before any job steps (runner_id 0). No Apple device or Apple Silicon tests have been run.
