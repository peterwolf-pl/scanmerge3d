import Foundation
import simd
let p = CapturePolicy()
func d(_ elapsed: Double, _ move: Double, _ rot: Double, _ speed: Double = 0, _ angular: Double = 0, _ first: Bool = false) -> Bool {
    p.decide(elapsed: elapsed, translation: move, rotation: rot, speed: speed, angularSpeed: angular, first: first).capture
}
precondition(d(0,0,0,0,0,true))
precondition(!d(2,1,0,1,0))
precondition(!d(2,0,90,0,90))
precondition(!d(0.1,1,10))
precondition(!d(0.5,0.01,1))
precondition(d(0.5,0.05,0))
precondition(d(0.5,0,6))
precondition(d(1.5,0,0))
precondition(!p.accepts(sharpness: 0))
precondition(p.accepts(sharpness: 5.0))
precondition(p.accepts(sharpness: 3.0, tagsDetected: 1))
precondition(!p.accepts(sharpness: 3.0, tagsDetected: 0))
var timed = p; timed.mode = .timed
precondition(timed.accepts(sharpness: 0))
precondition(timed.decide(elapsed: 0.5, translation: 0, rotation: 0, speed: 10, angularSpeed: 100, first: false).capture)
let flat = [UInt8](repeating: 100, count: 64*64)
let edges = (0..<64*64).map { UInt8(($0 % 64) % 4 < 2 ? 0 : 255) }
let a = flat.withUnsafeBufferPointer { lumaSharpness($0.baseAddress!, width:64,height:64,stride:64) }
let b = edges.withUnsafeBufferPointer { lumaSharpness($0.baseAddress!, width:64,height:64,stride:64) }
precondition(a == 0 && b > 12)
print("12 policy and sharpness checks passed; scores \(a), \(b)")

// Synthetic samples in ARKit session coordinates.
var coverage = CoverageProgress(cellLimit: 1)
let point = SIMD3<Float>(0.01, 0.01, -1.08)
let cell = SurfaceCell(sample: point)
let first = SIMD3<Float>(0.01, 0.01, 0)
let side = SIMD3<Float>(0.41, 0.01, 0) // enough translation and angular separation
let firstPreview = coverage.record([cell: point], camera: first, frameIndex: 0)!
precondition(firstPreview.amber == [point] && firstPreview.green.isEmpty && !firstPreview.capped)
precondition(coverage.record([cell: point], camera: side, frameIndex: 0) == nil) // same frame
for index in 1...4 {
    precondition(coverage.record([cell: point], camera: first, frameIndex: index) == nil) // dwell or rotate
}
let forward = SIMD3<Float>(0.01, 0.01, -0.5) // moved, but head-on angle is unchanged
precondition(coverage.record([cell: point], camera: forward, frameIndex: 5) == nil)
let smallAngle = SIMD3<Float>(0.17, 0.01, 0) // meets baseline but not angle
precondition(coverage.record([cell: point], camera: smallAngle, frameIndex: 6) == nil)
let differentLocation = SIMD3<Float>(0.09, 0.09, -1.08)
precondition(SurfaceCell(sample: differentLocation) == cell)
precondition(coverage.record([cell: differentLocation], camera: side, frameIndex: 7) == nil)
let otherCellPoint = SIMD3<Float>(-0.01, 0.01, -1.08)
let otherCell = SurfaceCell(sample: otherCellPoint)
precondition(otherCell.x == -1 && otherCell.z == -11)
let cappedPreview = coverage.record([otherCell: otherCellPoint], camera: side, frameIndex: 8)!
precondition(cappedPreview.capped && cappedPreview.amber == [point] && cappedPreview.green.isEmpty)
let nearby = SIMD3<Float>(0.025, 0.015, -1.07)
precondition(SurfaceCell(sample: nearby) == cell)
let greenPreview = coverage.record([cell: nearby], camera: side, frameIndex: 9)!
precondition(greenPreview.capped && greenPreview.amber.isEmpty && greenPreview.green == [point])
precondition(coverage.record([cell: point], camera: first, frameIndex: 10) == nil) // cannot regress
coverage.reset()
precondition(coverage.record([:], camera: first, frameIndex: 0) == nil)
let resetPreview = coverage.record([otherCell: otherCellPoint], camera: first, frameIndex: 1)!
precondition(!resetPreview.capped && resetPreview.amber == [otherCellPoint] && resetPreview.green.isEmpty)

var closeCoverage = CoverageProgress()
let closePoint = SIMD3<Float>(0, 0, -0.2)
let closeSample = [SurfaceCell(sample: closePoint): closePoint]
precondition(closeCoverage.record(closeSample, camera: .zero, frameIndex: 0)?.amber == [closePoint])
precondition(closeCoverage.record(closeSample, camera: SIMD3(0.08, 0, 0), frameIndex: 1) == nil) // angle but no baseline
print("Coverage checks passed: distinct saved viewpoints, sample proximity, cap and reset")

// Synthetic upright object in a translated tracking frame. Camera faces the guide point.
let target = SIMD3<Double>(2, 1, -3)
var orbit = ObjectOrbit()
for y in [-0.5, 0, 0.5] {
    for bin in 0..<8 {
        let angle = (Double(bin) + 0.5) * Double.pi / 4
        let ray = SIMD3(sin(angle), y, cos(angle))
        precondition(!orbit.record(target: target, camera: target + ray, forward: ray)) // looking away
        precondition(orbit.record(target: target, camera: target + ray, forward: -ray))
        precondition(!orbit.record(target: target, camera: target + ray, forward: -ray)) // dwell
    }
}
precondition(ObjectOrbit.Band.allCases.allSatisfy { orbit.count($0) == 8 })
var boundary = ObjectOrbit()
for x in [0.01, -0.01] {
    let ray = SIMD3<Double>(x, 0, 1)
    precondition(boundary.record(target: target, camera: target + ray, forward: -ray) == (x > 0))
}
precondition(!boundary.record(target: target, camera: target, forward: .zero))
precondition(!boundary.record(target: target, camera: SIMD3(.nan, 0, 0), forward: .zero))
print("Object orbit checks passed: three heights, translated target, full azimuth, aim, dwell and boundary jitter")

// 3D Room Geometry calibration & Red -> Yellow -> Green coverage checks
let roomJSON = """
{
  "name": "demo.plan.json",
  "stem": "demo",
  "kind": "plan",
  "units": "m",
  "walls": [
    {"id": "w1", "start": [0.0, 0.0], "end": [4.0, 0.0], "thickness": 0.14, "height": 2.4},
    {"id": "w2", "start": [0.0, 0.0], "end": [0.0, 3.0], "thickness": 0.14, "height": 2.4}
  ],
  "objects": [
    {"id": "o1", "category": "table", "center": [2.0, 1.5], "size": [1.0, 0.8, 0.6], "yaw_rad": 0.0}
  ],
  "metadata": {"floor_y_m": 0.0}
}
""".data(using: .utf8)!
let room = try JSONDecoder().decode(RoomGeometryModel.self, from: roomJSON)
let landmarks = room.calibrationLandmarks()
precondition(landmarks.count >= 4) // 3 deduped wall corners + 1 furniture object
let trueYaw = 0.65
let trueTrans = SIMD3<Double>(1.2, -0.3, -2.4)
let T_true = RoomCalibrator.matrixYUp(yawRad: trueYaw, translation: trueTrans)
let chosen = [landmarks[0].positionPlan, landmarks[1].positionPlan, landmarks[3].positionPlan]
let mapped = chosen.map { RoomCalibrator.transformPoint(T_true, $0) }
let fit = try RoomCalibrator.fitGravityAlignedSE3(planPoints: chosen, sessionPoints: mapped)
precondition(fit.pairRmseM < 1e-9)
precondition(abs(atan2(sin(fit.yawRad - trueYaw), cos(fit.yawRad - trueYaw))) < 1e-9)
precondition(simd_length(fit.translation - trueTrans) < 1e-9)

// Surface refinement snap from perturbed initial guess onto actual walls & furniture
let perturbedT = RoomCalibrator.matrixYUp(yawRad: trueYaw + 0.06, translation: trueTrans + SIMD3(0.12, 0, -0.10))
let perturbedFit = RoomCalibrationResult(T_session_plan: perturbedT, yawRad: trueYaw + 0.06,
                                         translation: trueTrans + SIMD3(0.12, 0, -0.10),
                                         pairRmseM: 0.1, pairMaxErrorM: 0.15, surfaceRmseM: nil, surfaceMatchRatio: nil)
var synthWalls: [SIMD3<Double>] = []
for t in stride(from: 0.3, through: 3.7, by: 0.35) {
    for h in [0.5, 1.5] { synthWalls.append(RoomCalibrator.transformPoint(T_true, SIMD3(t, h, 0.07))) }
}
for t in stride(from: 0.3, through: 2.7, by: 0.35) {
    for h in [0.5, 1.5] { synthWalls.append(RoomCalibrator.transformPoint(T_true, SIMD3(0.07, h, t))) }
}
let refined = RoomCalibrator.refineOnWallsAndObjects(initial: perturbedFit, geometry: room, sessionSamples: synthWalls)
precondition((refined.surfaceRmseM ?? 1.0) < 0.015)

// Red -> Yellow -> Green coverage progression on aligned walls & furniture
let roomCov = RoomSurfaceCoverage(geometry: room, patchStep: 0.40)
let s0 = roomCov.summary
precondition(s0.totalCount > 20 && s0.redCount == s0.totalCount && s0.yellowCount == 0 && s0.greenCount == 0)
let frontWallSamplePlan = roomCov.patches.first { $0.targetKind == "wall" && $0.normal.z > 0.5 }!
let T_plan_sess = simd_inverse(T_true)
let cam1Plan = frontWallSamplePlan.center + frontWallSamplePlan.normal * 1.2
let cam1Sess = SIMD3<Float>(RoomCalibrator.transformPoint(T_true, SIMD3<Double>(cam1Plan)))
let ptSess = SIMD3<Float>(RoomCalibrator.transformPoint(T_true, SIMD3<Double>(frontWallSamplePlan.center)))
precondition(roomCov.record(sessionSamples: [ptSess], cameraSession: cam1Sess, T_plan_session: T_plan_sess, frameIndex: 0))
let s1 = roomCov.summary
precondition(s1.yellowCount >= 1 && s1.greenCount == 0)
let cam2Plan = frontWallSamplePlan.center + frontWallSamplePlan.normal * 1.2 + SIMD3<Float>(0.55, 0, 0)
let cam2Sess = SIMD3<Float>(RoomCalibrator.transformPoint(T_true, SIMD3<Double>(cam2Plan)))
precondition(roomCov.record(sessionSamples: [ptSess], cameraSession: cam2Sess, T_plan_session: T_plan_sess, frameIndex: 1))
let s2 = roomCov.summary
precondition(s2.greenCount >= 1)
let hit = roomCov.hitTest(rayOriginPlan: SIMD3<Double>(cam1Plan), rayDirPlan: SIMD3<Double>(-frontWallSamplePlan.normal))
precondition(hit != nil && hit!.patch.targetKind == "wall")

// Custom 3D point picking + AprilTag landmark support
let snappedCorner = RoomGeometryModel.resolvePickedPoint(landmarks[0].positionPlan + SIMD3(0.05, 0.25, -0.04), from: landmarks)
precondition(snappedCorner.id == landmarks[0].id)
let customWallPt = RoomGeometryModel.resolvePickedPoint(SIMD3(2.5, 1.3, 0.07), from: landmarks, customIndex: 2)
precondition(customWallPt.kind == .custom && customWallPt.tagID == nil)
print("Room guidance checks passed: calibration, wall+furniture snap, Red/Yellow/Green progression, custom 3D pick & ray hit test")

// Phase 1.3: Bounded incremental AprilTag readiness
var tracker = TagReadinessTracker(minObservations: 3, minBaselineM: 0.12, maxSamplesPerMarker: 16, maxMarkers: 587)
tracker.record(tagIDs: [5, 5], cameraPosition: SIMD3(0, 0, 0)) // duplicate ID in same frame counts once
precondition(tracker.counts[5] == 1 && tracker.readyCount == 0)
tracker.record(tagIDs: [5], cameraPosition: SIMD3(0.05, 0, 0))
precondition(tracker.counts[5] == 2 && tracker.readyCount == 0)
tracker.record(tagIDs: [5], cameraPosition: SIMD3(0.11, 0, 0)) // < 0.12 m -> still not ready
precondition(tracker.counts[5] == 3 && tracker.readyCount == 0)
precondition(tracker.states[5]?.samples.count == 3)
tracker.record(tagIDs: [5], cameraPosition: SIMD3(0.125, 0, 0)) // reaches 0.125 m >= 0.12 m
precondition(tracker.counts[5] == 4 && tracker.readyCount == 1)
precondition(tracker.states[5]?.isReady == true && tracker.states[5]?.samples.isEmpty == true) // sample buffer freed

// Bounded unready history when dwelling in < 12 cm ball
for step in 0..<40 {
    let x = Float(step % 10) * 0.005
    tracker.record(tagIDs: [9], cameraPosition: SIMD3(x, 0, 0))
}
precondition(tracker.counts[9] == 40 && tracker.readyCount == 1)
precondition((tracker.states[9]?.samples.count ?? 99) <= 16)
tracker.record(tagIDs: [9], cameraPosition: SIMD3(0.15, 0, 0))
precondition(tracker.readyCount == 2 && tracker.states[9]?.samples.isEmpty == true)
tracker.record(tagIDs: [9], cameraPosition: SIMD3(.nan, 0, 0)) // ignores non-finite
precondition(tracker.counts[9] == 41)
tracker.reset()
precondition(tracker.counts.isEmpty && tracker.readyCount == 0 && tracker.states.isEmpty)

// Performance regression: 5,000 frames x 10 markers should complete rapidly in bounded memory
var perfTracker = TagReadinessTracker()
let t0 = DispatchTime.now().uptimeNanoseconds
let perfIDs = Array(0..<10)
for i in 0..<5_000 {
    let pos = SIMD3<Float>(Float(i) * 0.001, 0, 0)
    perfTracker.record(tagIDs: perfIDs, cameraPosition: pos)
}
let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
precondition(perfTracker.readyCount == 10 && perfTracker.counts[0] == 5_000)
precondition(perfTracker.states.values.allSatisfy { $0.samples.isEmpty })
precondition(elapsedMs < 1_000.0)

// Phase 1.3: TagFrameGate duplicate suppression, serial locking & epoch reset
var gate = TagFrameGate()
precondition(gate.reserve(timestamp: .nan, capture: true, overlayInterval: 0.35) == nil)
let t1 = gate.reserve(timestamp: 1.0, capture: true, overlayInterval: 0.35)!
precondition(t1.includeOverlay)
precondition(gate.isOccupied)
precondition(gate.reserve(timestamp: 1.5, capture: true, overlayInterval: 0.35) == nil) // single slot occupied
gate.invalidate() // session reset while worker is in-flight
precondition(gate.isOccupied) // never frees slot early while worker holds frame
precondition(gate.finish(t1) == false) // stale epoch rejected
precondition(!gate.isOccupied)
let t2 = gate.reserve(timestamp: 0.5, capture: false, overlayInterval: 0.35)! // reset allows fresh timestamps
precondition(gate.finish(t2) == true)
precondition(gate.reserve(timestamp: 0.5, capture: true, overlayInterval: 0.35) == nil) // duplicate timestamp suppressed
precondition(gate.reserve(timestamp: 0.4, capture: true, overlayInterval: 0.35) == nil) // backward timestamp suppressed

// Phase 1.3: TagDisplayThrottle coalescing & boundary flush
var published: [Int] = []
let throttle = TagDisplayThrottle<Int>(initial: 0, interval: 0.05) { published.append($0) }
throttle.latest = 1; throttle.schedule()
throttle.latest = 2; throttle.schedule()
throttle.latest = 3; throttle.schedule()
precondition(published.isEmpty)
RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.12))
precondition(published == [3])
throttle.latest = 4
throttle.flush()
precondition(published == [3, 4])

#if !SKIP_APRILTAG_C
// Phase 1.3: AprilTag C bridge buffer reuse & caller immutability
let bridge = sm_tag_create()!
defer { sm_tag_destroy(bridge) }
var luma = [UInt8](repeating: 128, count: 64 * 48)
for y in 16..<32 { for x in 20..<44 { luma[y * 64 + x] = 250 } }
let snapshot = luma
let grow1 = luma.withUnsafeBufferPointer { sm_tag_copy_luma(bridge, $0.baseAddress!, 64, 48, 64) }
precondition(grow1 == 1)
var detBuf = [Double](repeating: 0, count: 587 * 13)
let detCount1 = detBuf.withUnsafeMutableBufferPointer { sm_tag_detect(bridge, $0.baseAddress!, 587) }
precondition(detCount1 >= 0 && luma == snapshot) // input never mutated
let reuse = luma.withUnsafeBufferPointer { sm_tag_copy_luma(bridge, $0.baseAddress!, 64, 48, 64) }
precondition(reuse == 0) // scratch buffer reused without reallocation
let detCount2 = detBuf.withUnsafeMutableBufferPointer { sm_tag_detect(bridge, $0.baseAddress!, 587) }
precondition(detCount2 == detCount1)
let badStride = luma.withUnsafeBufferPointer { sm_tag_copy_luma(bridge, $0.baseAddress!, 64, 48, 32) }
precondition(badStride == -1)
precondition(sm_tag_configure(bridge, 1.5, 0) == 0)
precondition(sm_tag_configure(bridge, 0.5, 0) == -1) // invalid decimate
precondition(sm_tag_configure(bridge, 2.0, 5) == -1) // invalid hamming
#endif
print(String(format: "Phase 1.3 checks passed: readiness, gate, throttle, AprilTag C reuse (5k frames in %.2f ms)", elapsedMs))

// Phase 2: CaptureSettings presets, validation, profile store, export/import, reset & policy wiring
let builtIns = CaptureProfile.builtInProfiles()
precondition(builtIns.count == 5)
let byPreset = Dictionary(uniqueKeysWithValues: builtIns.map { ($0.preset, $0.settings) })
precondition(byPreset[.building]!.camera.minimumFrameIntervalMs == 500)
precondition(byPreset[.building]!.camera.translationThresholdMm == 100)
precondition(byPreset[.building]!.camera.rotationThresholdDeg == 10)
precondition(byPreset[.building]!.camera.maximumSpeedMps == 0.60)
precondition(byPreset[.building]!.camera.maximumAngularSpeedDegPerSec == 45)
precondition(byPreset[.building]!.camera.stationaryFrameIntervalSec == 2.0)
precondition(byPreset[.building]!.reconstruction.voxelSizeMm == 40)
precondition(byPreset[.building]!.reconstruction.textureAtlasSize == 1024)
precondition(byPreset[.building]!.reconstruction.frameStep == 3)

precondition(byPreset[.room]!.camera.minimumFrameIntervalMs == 250)
precondition(byPreset[.room]!.camera.translationThresholdMm == 40)
precondition(byPreset[.room]!.camera.maximumSpeedMps == 0.35)
precondition(byPreset[.room]!.reconstruction.voxelSizeMm == 20)
precondition(byPreset[.room]!.reconstruction.textureAtlasSize == 2048)

precondition(byPreset[.machine]!.camera.translationThresholdMm == 25)
precondition(byPreset[.machine]!.camera.maximumSpeedMps == 0.15)
precondition(byPreset[.machine]!.reconstruction.voxelSizeMm == 10)
precondition(byPreset[.detail]!.camera.translationThresholdMm == 15)
precondition(byPreset[.detail]!.camera.maximumSpeedMps == 0.10)
precondition(byPreset[.detail]!.reconstruction.voxelSizeMm == 5)
precondition(byPreset[.detail]!.reconstruction.textureAtlasSize == 4096)
precondition(byPreset[.detail]!.reconstruction.detailAccuracyNotice?.contains("sub-sensor") == true)

for profile in builtIns { try profile.settings.validate() }

var invalidDepth = CaptureSettings.default
invalidDepth.lidar.minimumDepthM = 4.0
invalidDepth.lidar.maximumDepthM = 2.0
var failedValidation = false
do { try invalidDepth.validate() } catch { failedValidation = true }
precondition(failedValidation)

var noDepthVariant = CaptureSettings.default
noDepthVariant.lidar.recordRawDepth = false
noDepthVariant.lidar.recordSmoothedDepth = false
failedValidation = false
do { try noDepthVariant.validate() } catch { failedValidation = true }
precondition(failedValidation)

let storeTmp = FileManager.default.temporaryDirectory.appendingPathComponent("sm_profiles_\(UUID().uuidString).json")
let suiteName = "scanmerge.test.\(UUID().uuidString)"
let suiteDefaults = UserDefaults(suiteName: suiteName)!
defer {
    try? FileManager.default.removeItem(at: storeTmp)
    suiteDefaults.removePersistentDomain(forName: suiteName)
}
let store = CaptureProfileStore(userDefaults: suiteDefaults, storageKey: "k", fileURL: storeTmp)
let dup = try store.duplicateProfile(id: store.activeProfile.id, named: "Workshop Machine")
try store.renameProfile(id: dup.id, to: "Workshop Press")
var edited = store.activeSettings
edited.camera.translationThresholdMm = 30
try store.updateActiveSettings(edited)
let exported = try store.exportProfileData(id: dup.id)
let reloadedStore = CaptureProfileStore(userDefaults: suiteDefaults, storageKey: "k", fileURL: storeTmp)
precondition(reloadedStore.activeProfile.name == "Workshop Press")
precondition(reloadedStore.activeSettings.camera.translationThresholdMm == 30)
let imported = try reloadedStore.importProfile(from: exported)
precondition(imported.name == "Workshop Press" && !imported.isBuiltIn)
reloadedStore.resetProfileToDefault(id: imported.id)
precondition(reloadedStore.activeSettings.camera.translationThresholdMm == 40) // Custom default = Room

let machinePolicy = CapturePolicy(settings: byPreset[.machine]!, thermalSlowdownFactor: 2.0)
precondition(machinePolicy.minimumInterval == 0.5)
precondition(machinePolicy.minimumTranslation == 0.025)
precondition(!machinePolicy.decide(elapsed: 0.4, translation: 0.03, rotation: 0, speed: 0.10, angularSpeed: 5, first: false).capture)
precondition(machinePolicy.decide(elapsed: 0.5, translation: 0.03, rotation: 0, speed: 0.10, angularSpeed: 5, first: false).capture)
precondition(CaptureSettings.parameterCatalog.count >= 20)
print("Phase 2 checks passed: presets, validation, profile store, export/import, reset & policy wiring")

// Phase 3: Adaptive AprilTag detector hysteresis & enriched marker quality statuses
precondition(AprilTagDetectionSettings.DetectionQuality.energySaving.quadDecimate == 3.0)
precondition(AprilTagDetectionSettings.DetectionQuality.standard.quadDecimate == 2.0)
precondition(AprilTagDetectionSettings.DetectionQuality.highAccuracy.quadDecimate == 1.5)
precondition(AprilTagDetectionSettings.DetectionQuality.calibration.quadDecimate == 1.0)

let legacyTagJSON = #"{"detectionQuality":"standard","detectionFrequencyHz":10,"minimumDecisionMargin":22,"maximumHammingDistance":0,"minimumObservationCount":3,"minimumCameraBaselineM":0.12,"expectedMarkerSizeM":0.10,"automaticMarkerReadiness":true}"#
let decodedLegacyTag = try JSONDecoder().decode(AprilTagDetectionSettings.self, from: Data(legacyTagJSON.utf8))
precondition(decodedLegacyTag.adaptiveModeSwitching == true)
precondition(decodedLegacyTag.minimumDecisionMargin == 22)

var adaptive = AdaptiveAprilTagController(
    baseProfile: .standard,
    minimumDecisionMargin: 20.0,
    enabled: true,
    dwellFramesRequired: 3,
    minSwitchIntervalSec: 2.0,
    processingBudgetMs: 35.0
)
// Single spike of small distant marker should NOT immediately flip mode (anti-thrashing)
let lowObs1 = AdaptiveAprilTagController.Observation(
    timestampSec: 1.0, minMarkerPixelSize: 18.0, minDecisionMargin: 22.0,
    cameraSpeedMps: 0.05, angularSpeedDegPerSec: 3.0, processingTimeMs: 12.0,
    estimatedDistanceM: 3.2, thermalLevel: .nominal
)
precondition(adaptive.update(lowObs1) == (.standard, false))
let lowObs2 = AdaptiveAprilTagController.Observation(
    timestampSec: 1.5, minMarkerPixelSize: 18.0, minDecisionMargin: 22.0,
    cameraSpeedMps: 0.05, angularSpeedDegPerSec: 3.0, processingTimeMs: 12.0,
    estimatedDistanceM: 3.2, thermalLevel: .nominal
)
precondition(adaptive.update(lowObs2) == (.standard, false))
let lowObs3 = AdaptiveAprilTagController.Observation(
    timestampSec: 2.2, minMarkerPixelSize: 18.0, minDecisionMargin: 22.0,
    cameraSpeedMps: 0.05, angularSpeedDegPerSec: 3.0, processingTimeMs: 12.0,
    estimatedDistanceM: 3.2, thermalLevel: .nominal
)
precondition(adaptive.update(lowObs3) == (.highAccuracy, true))

// Immediate safety downgrade when device hits critical thermal pressure
let criticalObs = AdaptiveAprilTagController.Observation(
    timestampSec: 2.4, minMarkerPixelSize: 18.0, minDecisionMargin: 22.0,
    cameraSpeedMps: 0.05, angularSpeedDegPerSec: 3.0, processingTimeMs: 12.0,
    estimatedDistanceM: 3.2, thermalLevel: .critical
)
precondition(adaptive.update(criticalObs) == (.energySaving, true))
adaptive.reset()
precondition(adaptive.activeProfile == .standard)

// Enriched MarkerObservation status progression & viewpoint spread
precondition(Set([
    TagReadinessTracker.MarkerStatus.notDetected,
    .detected,
    .insufficientObservations,
    .weakGeometry,
    .readyForRegistration,
    .rejected,
    .validated,
]).count == 7)

var qualityTracker = TagReadinessTracker(minObservations: 3, minBaselineM: 0.15)
qualityTracker.record(
    observations: [TagReadinessTracker.MarkerObservation(
        id: 10, decisionMargin: 52.0, hamming: 0, pixelSpan: 48.0,
        viewDirection: SIMD3<Float>(0, 0, -1)
    )],
    cameraPosition: SIMD3<Float>(0, 0, 0)
)
precondition(qualityTracker.statuses[10] == .detected)
qualityTracker.record(
    observations: [TagReadinessTracker.MarkerObservation(
        id: 10, decisionMargin: 50.0, hamming: 0, pixelSpan: 47.0,
        viewDirection: SIMD3<Float>(0.02, 0, -1)
    )],
    cameraPosition: SIMD3<Float>(0.02, 0, 0)
)
precondition(qualityTracker.statuses[10] == .insufficientObservations)
qualityTracker.record(
    observations: [TagReadinessTracker.MarkerObservation(
        id: 10, decisionMargin: 51.0, hamming: 0, pixelSpan: 46.0,
        viewDirection: SIMD3<Float>(0.04, 0, -1)
    )],
    cameraPosition: SIMD3<Float>(0.03, 0, 0)
)
precondition(qualityTracker.statuses[10] == .weakGeometry)
let weakScore = qualityTracker.states[10]!.qualityScore
qualityTracker.record(
    observations: [TagReadinessTracker.MarkerObservation(
        id: 10, decisionMargin: 55.0, hamming: 0, pixelSpan: 50.0,
        viewDirection: SIMD3<Float>(0.45, 0.1, -0.89)
    )],
    cameraPosition: SIMD3<Float>(0.25, 0, 0)
)
precondition(qualityTracker.statuses[10] == .readyForRegistration)
precondition(qualityTracker.states[10]!.viewpointSpreadDeg > 20.0)
precondition(qualityTracker.states[10]!.qualityScore > weakScore)
print("Phase 3 checks passed: AdaptiveAprilTagController, MarkerStatus & enriched MarkerObservation")
