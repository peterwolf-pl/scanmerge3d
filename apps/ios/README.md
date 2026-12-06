# ScanMergeCapture 2.0 · native iOS capture

The phone records local source observations; the Mac reconstructs. **Room scan** is the default. Choose **Object photos** before starting an independent object take. Neither workflow requires Wi-Fi, a receiver, cloud storage or a subscription. There is no live Wi-Fi camera feed, on-phone museum mesh or TrueDepth scanner.

## Build and run

Use Xcode with an iOS SDK, XcodeGen, and an ARKit world-tracking capable iPhone running iOS 17 or later. From the repository:

```bash
cd apps/ios
# First checkout only: fetch the pinned AprilTag dependency if not already prepared.
test -d Vendor/AprilTag || bash prepare-apriltag.sh
xcodegen generate
open ScanMergeCapture.xcodeproj
```

`project.yml` is authoritative; the generated Xcode project is ignored by git. In Xcode choose your development team, connect your iPhone, select it as the destination and Run. Allow camera access. File sharing and the bundle ID `pl.scanmerge3d.capture` are unchanged. Build verification without installing/signing: `xcodebuild -project ScanMergeCapture.xcodeproj -scheme ScanMergeCapture -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build`. Host-side policy, incremental readiness, frame gate, UI throttle, and AprilTag C bridge reuse checks: `bash test-policy.sh`.

## Room scan (existing package and transfer)

Label the room/section in Scan options (`CaptureSettingsView`), select a capture profile (`Building`, `Room`, `Machine`, `Detail`, or duplicate/customize/import/export `Custom`), choose adaptive or timed sampling, then Start room scan. Move slowly and overlap views. LiDAR is detected at runtime; raw and/or smoothed depth variants can be recorded without altering raw measurements. Amber marks ask for another angle; green marks indicate nearby high-confidence depth samples from sufficiently different saved viewpoints. An unmarked area is unknown. The bounded writer records RGB, calibration, poses, AprilTag 36h11 observations, available depth/confidence, and the effective `capture_settings` in `manifest.json`. It does not reconstruct a mesh. Storage segments do not reset tracking; an independent session (or optional session duration limit) does. Finish and copy the **whole** `.scanmerge` package using Files/Finder or use the optional paired Mac transfer for finished room sessions. See [capture guide](../../docs/INTELLIGENT_CAPTURE.md), [AprilTag setup](../../docs/NATIVE_APRILTAG.md) and [transfer](../../docs/TRANSFER.md).

## Object photos (independent Mac photo set)

1. Select Object photos, enter an inventory ID or label, and start. Keep the object stationary. Stand clear of heritage surfaces; use diffuse lighting and freestanding reference targets, never stickers or coatings. Rear-camera ARKit requests a high-resolution frame when a recommended configuration is available; otherwise the shutter saves the current ARKit video-frame image and reports that mode. This is not a Camera-app/RAW original or a front-depth capture.
2. Optionally point the crosshair at a textured part near the middle of the object and lock the orbit guide. The amber mark is a tracked feature near the optical axis, **not** an estimated object center. Check its position (it could be the background); re-aim before taking photos. With no suitable feature, take photos without the guide. Take photo requires normal tracking. Hold still for each shot, overlap neighboring shots and vary height. Low-detail images are kept and flagged, not silently deleted.
3. Each qualifying **saved** camera center fills at most one of eight azimuth sectors in a low, level or high band about that feature (elevation cutoffs ±15°). The guide requires at least 8 cm from existing credited viewpoints, a view aimed within 25° of the feature, and a passing luma-detail heuristic. Unreachable angles may remain empty. Counts indicate viewpoint diversity, not subject identification, visibility, reconstruction readiness or accuracy. The Mac worker requires ≥20 images; even 24 filled bins do not guarantee a good model.
4. Finish, then **Export a copy of this take** to a Files destination, or copy `ObjectSets` from Finder → iPhone → Files → ScanMergeCapture over USB. Past takes remain in Files → On My iPhone → ScanMergeCapture. Preserve the complete take (including metadata). In [native Mac Studio](../macos-app/README.md), open **Object Photos / USDZ → Import iOS Object Take…** and select the folder containing `take.json`. Do not rearrange its files. Select that archived take in Studio with the native Object Capture worker configured ([Mac setup and independent placement](../../docs/OBJECT_CAPTURE.md)). The room LAN uploader does not ingest object sets. Verify copy counts and bytes/checksums on the Mac before archiving; never discard the phone originals merely because a model exists.

```
Documents/ObjectSets/<take-uuid>/
  take.json                              # label, unique tracking frame, device, state, optional guide point
  photos/<take-uuid>/photo_00000000.jpg   # flat input to the Mac worker
  metadata/photo_00000000/
    photo.json                           # image path, dimensions, timestamp, K, T_arkit_camera, capture source, luma detail
    exif.plist                           # EXIF dictionary provided by this ARFrame
    depth.f32le, confidence.u8           # only if supplied for this exact frame
```

The immutable source JPEG is the app’s first encoding of the returned camera buffer (sRGB, no intentional resizing or rotation); there is no separate encoded original from this ARKit API. Dimensions must match the returned frame’s camera calibration. K and the camera-to-session pose are row-major; ARKit is right-handed Y-up, looks down −Z, metric translations; timestamps are ARKit monotonic seconds, not wall-clock. Depth/confidence follow the [room raster conventions](../../docs/CAPTURE_V1.md). No lens distortion, depth or room/object transform is inferred. Sidecars are archival: the Mac photogrammetry worker consumes images, not these poses. Each new take resets ARKit. Keep separate takes separate until their frames have been independently registered.

The writer holds at most one requested photo transaction; sidecars are written first and the final atomic JPEG commits the photo. A stop waits for the pending shot. After interruption or a crash, archive the entire partial take; count only committed JPEGs with matching metadata, not leftover metadata directories. Partial sets are not an assertion of completeness.

## Field validation still required

On physical RGB-only and LiDAR devices, check UI/orientation, guide alignment, actual still sizes, EXIF, intrinsics reprojection, depth/confidence alignment, write latency, interruptions, thermal/storage limits and full Files/Finder handoff. Compare bytes on the Mac, run its worker and inspect surfaces against independent physical checkpoints. Synthetic policy tests and simulator/device-SDK compilation do not validate camera behavior or field accuracy.
