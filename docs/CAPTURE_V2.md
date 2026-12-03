# Capture v2: bounded storage segments

Every independent ARKit session has one UUID and one manifest. The recorder rotates storage directories after 120 seconds or 240 committed frames, whichever comes first. Frame indices remain global to the session. A directory boundary does not reset ARKit or change the coordinate frame. Interruptions still end the session.

Layout: session.scanmerge/segment_000000/frame_00000000/ and subsequent segments. The Mac reader supports both v1 and v2, rejects mixed layouts, missing or duplicate indices and inconsistent complete manifests. Hidden staging folders are ignored. Per-frame data is unchanged from CAPTURE_V1.md.

This is storage segmentation, not independent optimized submaps. Long tracking sessions can still drift. Real device compilation, storage throughput, and long-duration verification are pending.
