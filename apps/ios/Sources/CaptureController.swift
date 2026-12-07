import ARKit
import Combine
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import UIKit
import simd

struct LiveAprilTagOverlay: Identifiable, Equatable {
    let id: Int
    let imageCenterNorm: CGPoint
    let imageCornersNorm: [CGPoint]
    let sessionPoint: SIMD3<Double>?
}

private struct CaptureDisplayState: Equatable {
    var frames = 0
    var blurredFrames = 0
    var guidance = "Ready"
    var visibleTags: [Int] = []
    var seenTags: Set<Int> = []
    var tagCounts: [Int: Int] = [:]
    var markerStatuses: [Int: TagReadinessTracker.MarkerStatus] = [:]
    var baselineReadyTags = 0
    var activeTagProfile: AprilTagDetectionSettings.DetectionQuality = .standard
    var coveragePreview = CoverageProgress.Preview()
    var liveTagOverlays: [LiveAprilTagOverlay] = []
    var qualityWarnings: [String] = []
    var localNextBestView: NextBestViewAdvisor.Recommendation? = nil
}

/// Capture state and ARSession delegate callbacks are on main; coverage evidence stays on the writer.
/// At most one frame is retained by the serial disk writer.
final class CaptureController: NSObject, ObservableObject, ARSessionDelegate {
    let session = ARSession()
    let supported = ARWorldTrackingConfiguration.isSupported
    let lidarAvailable = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    @Published private(set) var active = false
    @Published private(set) var pausedForReview = false
    @Published private(set) var finishing = false
    @Published private(set) var frames = 0
    @Published private(set) var status = "Ready"
    @Published private(set) var tracking = "Idle"
    private let writer = DispatchQueue(label: "scanmerge.capture.writer", qos: .utility)
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let detector = NativeAprilTagDetector()
    @Published private(set) var visibleTags: [Int] = []
    @Published private(set) var seenTags: Set<Int> = []
    private var root: URL?
    private var manifest: Manifest?
    private var lastTimestamp = -Double.infinity
    private var stopReason = ""
    private var segmentIndex = 0
    private var segmentStart: Double?
    private let segmentDuration = 120.0
    private let maxSegmentFrames = 240
    private var segmentFrames = 0
    @Published private(set) var segmentNumber = 1
    // Initial bounded sampling policy; tune from device benchmarks.
    @Published var mode: CapturePolicy.Mode = .adaptive
    @Published private(set) var guidance = "Ready"
    @Published private(set) var blurredFrames = 0
    @Published private(set) var coveragePreview = CoverageProgress.Preview()
    @Published private(set) var tagCounts: [Int: Int] = [:]
    @Published private(set) var markerStatuses: [Int: TagReadinessTracker.MarkerStatus] = [:]
    @Published private(set) var baselineReadyTags = 0
    @Published private(set) var activeTagProfile: AprilTagDetectionSettings.DetectionQuality = .standard
    @Published private(set) var profiles: [CaptureProfile]
    @Published private(set) var activeProfile: CaptureProfile
    @Published private(set) var settings: CaptureSettings
    @Published private(set) var qualityWarnings: [String] = []
    @Published private(set) var estimatedRemainingTimeText: String?
    @Published private(set) var localNextBestView: NextBestViewAdvisor.Recommendation?
    var onSessionCompleted: ((URL) -> Void)?
    private let profileStore = CaptureProfileStore()
    private var tagReadiness = TagReadinessTracker()
    private var adaptiveTag = AdaptiveAprilTagController()
    private var frameGate = TagFrameGate()
    private var displayThrottle: TagDisplayThrottle<CaptureDisplayState>!
    private var normalTrackingFrames = 0
    private var trackingInterruptionCount = 0
    private var lastTrackingInterruptionReason: String?
    private var inLimitedTracking = false
    private var policy = CapturePolicy()
    private var activeSettings: CaptureSettings
    private var lastPose: simd_float4x4?
    private var motionPose: simd_float4x4?
    private var motionTimestamp: Double?
    private var sessionStartTimestamp: Double?
    private var lastAttempt = -Double.infinity
    private var lastStorageCheck = -Double.infinity
    private var lastExposureDuration: Double?
    private var lastAngularSpeed = 0.0
    private var coverage = CoverageProgress()
    private var cachedIncompleteTargets: [NextBestViewAdvisor.SurfaceTarget] = []
    private var cachedLocalStats = SpatialCoverageStats()
    @Published private(set) var sessionIDString: String?
    @Published private(set) var liveTagOverlays: [LiveAprilTagOverlay] = []
    private var previewRunning = false
    private var previewFrameCounter = 0
    private var lastGuidanceSampleTime = -Double.infinity
    var onGuidanceFrame: (([SurfaceSampleDetail], simd_float4x4, [NextBestViewAdvisor.MarkerTarget], ClosedRange<Double>, Double, Int) -> Void)?

    override init() {
        let initialProfiles = profileStore.profiles
        let initialActive = profileStore.activeProfile
        let initialSettings = profileStore.activeSettings
        self.profiles = initialProfiles
        self.activeProfile = initialActive
        self.settings = initialSettings
        self.activeSettings = initialSettings
        self.mode = initialSettings.samplingMode
        self.activeTagProfile = initialSettings.aprilTag.detectionQuality
        super.init()
        self.policy = CapturePolicy(settings: initialSettings)
        self.tagReadiness = TagReadinessTracker(
            minObservations: initialSettings.aprilTag.minimumObservationCount,
            minBaselineM: Float(initialSettings.aprilTag.minimumCameraBaselineM)
        )
        self.adaptiveTag = AdaptiveAprilTagController(
            baseProfile: initialSettings.aprilTag.detectionQuality,
            minimumDecisionMargin: initialSettings.aprilTag.minimumDecisionMargin,
            enabled: initialSettings.aprilTag.adaptiveModeSwitching
        )
        rebuildDisplayThrottle(interval: initialSettings.performance.uiPublishIntervalSec)
        let april = initialSettings.aprilTag
        writer.async { [weak self] in self?.detector.configure(april) }
        refreshStorageEstimate()
        session.delegate = self
        session.delegateQueue = .main
    }

    private func rebuildDisplayThrottle(interval: TimeInterval) {
        displayThrottle = TagDisplayThrottle(initial: CaptureDisplayState(), interval: interval) { [weak self] state in
            guard let self else { return }
            if self.frames != state.frames { self.frames = state.frames }
            if self.blurredFrames != state.blurredFrames { self.blurredFrames = state.blurredFrames }
            if self.guidance != state.guidance { self.guidance = state.guidance }
            if self.visibleTags != state.visibleTags { self.visibleTags = state.visibleTags }
            if self.seenTags != state.seenTags { self.seenTags = state.seenTags }
            if self.tagCounts != state.tagCounts { self.tagCounts = state.tagCounts }
            if self.markerStatuses != state.markerStatuses { self.markerStatuses = state.markerStatuses }
            if self.baselineReadyTags != state.baselineReadyTags { self.baselineReadyTags = state.baselineReadyTags }
            if self.activeTagProfile != state.activeTagProfile { self.activeTagProfile = state.activeTagProfile }
            if self.coveragePreview != state.coveragePreview { self.coveragePreview = state.coveragePreview }
            if self.liveTagOverlays != state.liveTagOverlays { self.liveTagOverlays = state.liveTagOverlays }
            if self.qualityWarnings != state.qualityWarnings { self.qualityWarnings = state.qualityWarnings }
            if self.localNextBestView != state.localNextBestView { self.localNextBestView = state.localNextBestView }
        }
    }

    private func syncFromStore() {
        profiles = profileStore.profiles
        activeProfile = profileStore.activeProfile
        settings = profileStore.activeSettings
        activeSettings = settings
        mode = settings.samplingMode
        policy = CapturePolicy(settings: settings)
        activeTagProfile = settings.aprilTag.detectionQuality
        adaptiveTag = AdaptiveAprilTagController(
            baseProfile: settings.aprilTag.detectionQuality,
            minimumDecisionMargin: settings.aprilTag.minimumDecisionMargin,
            enabled: settings.aprilTag.adaptiveModeSwitching
        )
        let april = settings.aprilTag
        writer.async { [weak self] in self?.detector.configure(april) }
        refreshStorageEstimate()
    }

    func selectProfile(id: UUID) {
        guard !active, !finishing else { return }
        profileStore.selectProfile(id: id)
        syncFromStore()
    }

    func applySettings(_ updated: CaptureSettings) -> String? {
        guard !active, !finishing else { return "Stop capture before modifying settings." }
        do {
            try profileStore.updateActiveSettings(updated)
            syncFromStore()
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    func duplicateActiveProfile(named name: String) -> String? {
        guard !active, !finishing else { return "Stop capture before duplicating profiles." }
        do {
            try profileStore.duplicateProfile(id: activeProfile.id, named: name)
            syncFromStore()
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    func renameActiveProfile(to name: String) -> String? {
        guard !active, !finishing else { return "Stop capture before renaming profiles." }
        do {
            try profileStore.renameProfile(id: activeProfile.id, to: name)
            syncFromStore()
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    func deleteProfile(id: UUID) {
        guard !active, !finishing else { return }
        try? profileStore.deleteProfile(id: id)
        syncFromStore()
    }

    func resetActiveProfileToDefault() {
        guard !active, !finishing else { return }
        profileStore.resetProfileToDefault(id: activeProfile.id)
        syncFromStore()
    }

    func exportActiveProfileJSON() -> String? {
        guard let data = try? profileStore.exportProfileData(id: activeProfile.id) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    func importProfile(data: Data) -> String? {
        guard !active, !finishing else { return "Stop capture before importing profiles." }
        do {
            try profileStore.importProfile(from: data)
            syncFromStore()
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    func refreshStorageEstimate(availableBytesOverride: Int64? = nil) {
        let bytes: Int64?
        if let availableBytesOverride {
            bytes = availableBytesOverride
        } else if let docs = try? FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                         appropriateFor: nil, create: false),
                  let values = try? docs.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]) {
            bytes = values.volumeAvailableCapacityForImportantUsage
        } else {
            bytes = nil
        }
        guard let bytes else {
            estimatedRemainingTimeText = nil
            return
        }
        let sec = settings.estimatedRemainingRecordingSeconds(availableBytes: bytes)
        let mins = Int(sec / 60.0)
        if mins >= 120 {
            estimatedRemainingTimeText = "~\(mins / 60)h \(mins % 60)m (\(bytes / (1024 * 1024)) MiB free)"
        } else {
            estimatedRemainingTimeText = "~\(max(0, mins))m (\(bytes / (1024 * 1024)) MiB free)"
        }
    }

    private func makeARConfiguration(for configSettings: CaptureSettings) -> ARWorldTrackingConfiguration {
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = []
        if lidarAvailable {
            if configSettings.lidar.recordRawDepth {
                config.frameSemantics.insert(.sceneDepth)
            }
            if configSettings.lidar.recordSmoothedDepth &&
               ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) {
                config.frameSemantics.insert(.smoothedSceneDepth)
            } else if configSettings.lidar.recordSmoothedDepth && !configSettings.lidar.recordRawDepth {
                config.frameSemantics.insert(.sceneDepth)
            }
        }
        if configSettings.camera.highResolutionPhotoCapture || configSettings.camera.rgbRecordingQuality == .maximum {
            if let hiRes = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
                config.videoFormat = hiRes
            } else if let best = ARWorldTrackingConfiguration.supportedVideoFormats.max(by: {
                ($0.imageResolution.width * $0.imageResolution.height) < ($1.imageResolution.width * $1.imageResolution.height)
            }) {
                config.videoFormat = best
            }
        }
        return config
    }

    func preparePreviewIfNeeded() {
        guard supported, !active, !finishing, !previewRunning else { return }
        previewRunning = true
        let config = makeARConfiguration(for: settings)
        tracking = "Initializing"
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    func resetTrackingForRecalibration() {
        guard supported, !active, !finishing else { return }
        frameGate.invalidate()
        previewRunning = true
        let config = makeARConfiguration(for: settings)
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    func sampleCalibrationPoint(normalizedScreenPoint: CGPoint = CGPoint(x: 0.5, y: 0.5),
                                viewportSize: CGSize = .zero,
                                orientation: UIInterfaceOrientation = .portrait,
                                raycastFallback: SIMD3<Double>? = nil) -> SIMD3<Double>? {
        guard let frame = session.currentFrame else { return raycastFallback }
        let imagePoint: CGPoint
        if viewportSize.width > 0 && viewportSize.height > 0 {
            let inv = frame.displayTransform(for: orientation, viewportSize: viewportSize).inverted()
            imagePoint = normalizedScreenPoint.applying(inv)
        } else {
            imagePoint = normalizedScreenPoint
        }
        if imagePoint.x >= 0, imagePoint.x <= 1, imagePoint.y >= 0, imagePoint.y <= 1,
           let depthPt = sampleLiDARPoint(in: frame, normalizedPoint: imagePoint) {
            return depthPt
        }
        return raycastFallback
    }

    func projectImagePointToViewport(_ imgNorm: CGPoint, viewportSize: CGSize, orientation: UIInterfaceOrientation) -> CGPoint? {
        guard viewportSize.width > 0, viewportSize.height > 0, let frame = session.currentFrame else { return nil }
        let t = frame.displayTransform(for: orientation, viewportSize: viewportSize)
        let vp = imgNorm.applying(t)
        return CGPoint(x: vp.x * viewportSize.width, y: vp.y * viewportSize.height)
    }

    private func buildTagOverlays(from tagFrame: NativeTagFrame, frame: ARFrame) -> [LiveAprilTagOverlay] {
        let w = Double(max(1, tagFrame.image_width))
        let h = Double(max(1, tagFrame.image_height))
        return tagFrame.detections.map { det in
            let cn = CGPoint(x: det.center_px[0] / w, y: det.center_px[1] / h)
            let cornersN = det.corners_px.map { CGPoint(x: $0[0] / w, y: $0[1] / h) }
            let pt3 = sampleLiDARPoint(in: frame, normalizedPoint: cn)
            return LiveAprilTagOverlay(id: det.id, imageCenterNorm: cn, imageCornersNorm: cornersN, sessionPoint: pt3)
        }
    }

    private static func markerPixelSpan(_ det: NativeTag) -> Double {
        guard det.corners_px.count == 4 else { return 0 }
        var total = 0.0
        for i in 0..<4 {
            let a = det.corners_px[i], b = det.corners_px[(i + 1) % 4]
            total += hypot(b[0] - a[0], b[1] - a[1])
        }
        return total / 4.0
    }

    private func buildMarkerObservations(from tagFrame: NativeTagFrame, frame: ARFrame) -> [TagReadinessTracker.MarkerObservation] {
        let w = Double(max(1, tagFrame.image_width))
        let h = Double(max(1, tagFrame.image_height))
        let T = frame.camera.transform
        let camPos = SIMD3<Double>(Double(T.columns.3.x), Double(T.columns.3.y), Double(T.columns.3.z))
        let k = frame.camera.intrinsics
        let fx = Double(k[0][0]), fy = Double(k[1][1]), cx = Double(k[2][0]), cy = Double(k[2][1])
        return tagFrame.detections.map { det in
            let span = Self.markerPixelSpan(det)
            var dir: SIMD3<Float>?
            if fx > 0, fy > 0 {
                let u = det.center_px[0], v = det.center_px[1]
                let localRay = SIMD4<Float>(Float((u - cx) / fx), Float(-(v - cy) / fy), -1.0, 0.0)
                let worldRay = T * localRay
                let v3 = SIMD3<Float>(worldRay.x, worldRay.y, worldRay.z)
                if simd_length_squared(v3) > 1e-6 { dir = simd_normalize(v3) }
            }
            if dir == nil {
                let cn = CGPoint(x: det.center_px[0] / w, y: det.center_px[1] / h)
                if let pt = sampleLiDARPoint(in: frame, normalizedPoint: cn) {
                    let delta = pt - camPos
                    let v3 = SIMD3<Float>(Float(delta.x), Float(delta.y), Float(delta.z))
                    if simd_length_squared(v3) > 1e-6 { dir = simd_normalize(v3) }
                }
            }
            return TagReadinessTracker.MarkerObservation(
                id: det.id,
                decisionMargin: det.decision_margin,
                hamming: det.hamming,
                pixelSpan: span,
                viewDirection: dir
            )
        }
    }

    private func updateAdaptiveTagProfile(timestamp: Double, tags: NativeTagFrame?, overlays: [LiveAprilTagOverlay]?,
                                        speed: Double, angularSpeed: Double, durationMs: Double,
                                        cameraPos: SIMD3<Double>) {
        let minSpan = tags?.detections.map(Self.markerPixelSpan).filter { $0 > 0 }.min()
        let minMargin = tags?.detections.map(\.decision_margin).min()
        let dist = overlays?.compactMap(\.sessionPoint).map { simd_distance($0, cameraPos) }.max()
        let obs = AdaptiveAprilTagController.Observation(
            timestampSec: timestamp,
            minMarkerPixelSize: minSpan,
            minDecisionMargin: minMargin,
            cameraSpeedMps: speed,
            angularSpeedDegPerSec: angularSpeed,
            processingTimeMs: durationMs,
            estimatedDistanceM: dist,
            thermalLevel: AdaptiveAprilTagController.ThermalLevel(processThermalState: ProcessInfo.processInfo.thermalState)
        )
        let res = adaptiveTag.update(obs)
        if res.changed {
            let next = res.profile
            displayThrottle.latest.activeTagProfile = next
            writer.async { [weak self] in self?.detector.setDetectionProfile(next) }
        }
    }

    func currentCameraRay() -> (origin: SIMD3<Double>, direction: SIMD3<Double>)? {
        guard let frame = session.currentFrame else { return nil }
        let T = frame.camera.transform
        let origin = SIMD3<Double>(Double(T.columns.3.x), Double(T.columns.3.y), Double(T.columns.3.z))
        // ARKit camera looks along -Z in camera local coordinates.
        let dir = SIMD3<Double>(Double(-T.columns.2.x), Double(-T.columns.2.y), Double(-T.columns.2.z))
        return (origin, simd_normalize(dir))
    }

    func start(label: String, preserveWorldTracking: Bool = false) {
        guard supported, !active, !finishing else { return }
        do {
            let docs = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                   appropriateFor: nil, create: true)
            var runSettings = settings
            runSettings.samplingMode = mode
            try runSettings.validate()
            activeSettings = runSettings
            let id = UUID().uuidString
            sessionIDString = id
            let url = docs.appendingPathComponent(id + ".scanmerge", isDirectory: true)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
            let info = Manifest(schema_version: 2, session_id: id, label: label,
                                created_at: ISO8601DateFormatter().string(from: Date()),
                                device_model: UIDevice.current.model,
                                os_version: UIDevice.current.systemVersion,
                                lidar_enabled: lidarAvailable, state: "recording",
                                frame_count: 0, stop_reason: nil,
                                capture_settings: runSettings)
            try Self.writeJSON(info, to: url.appendingPathComponent("manifest.json"))
            root = url
            manifest = info
            policy = CapturePolicy(settings: runSettings)
            lastPose = nil
            motionPose = nil
            motionTimestamp = nil
            sessionStartTimestamp = nil
            lastAttempt = -.infinity
            lastStorageCheck = -.infinity
            lastExposureDuration = nil
            // Enqueue before running ARKit so the first frame uses a fresh evidence map.
            let aprilCfg = runSettings.aprilTag
            adaptiveTag = AdaptiveAprilTagController(
                baseProfile: aprilCfg.detectionQuality,
                minimumDecisionMargin: aprilCfg.minimumDecisionMargin,
                enabled: aprilCfg.adaptiveModeSwitching
            )
            writer.async { [weak self] in
                self?.coverage.reset()
                self?.detector.configure(aprilCfg)
            }
            frameGate.invalidate()
            tagReadiness = TagReadinessTracker(
                minObservations: runSettings.aprilTag.minimumObservationCount,
                minBaselineM: Float(runSettings.aprilTag.minimumCameraBaselineM)
            )
            rebuildDisplayThrottle(interval: runSettings.performance.uiPublishIntervalSec)
            displayThrottle.latest = CaptureDisplayState(
                guidance: "Move slowly and capture shared tags",
                activeTagProfile: aprilCfg.detectionQuality
            )
            displayThrottle.flush()
            normalTrackingFrames = 0
            trackingInterruptionCount = 0
            lastTrackingInterruptionReason = nil
            inLimitedTracking = false
            cachedIncompleteTargets = []
            cachedLocalStats = SpatialCoverageStats()
            lastAngularSpeed = 0
            pausedForReview = false
            segmentIndex = 0
            segmentNumber = 1
            segmentStart = nil
            segmentFrames = 0
            lastTimestamp = -.infinity
            active = true
            tracking = "Initializing"
            status = "Recording independent session " + id.prefix(8)
            let config = makeARConfiguration(for: runSettings)
            // No AR mesh reconstruction: avoid retaining an entire room mesh.
            let runOptions: ARSession.RunOptions = (preserveWorldTracking && previewRunning)
                ? [] : [.resetTracking, .removeExistingAnchors]
            previewRunning = true
            session.run(config, options: runOptions)
        } catch { status = "Start failed: " + error.localizedDescription }
    }

    func pauseForCompletionReview() {
        guard active, !pausedForReview, !finishing else { return }
        pausedForReview = true
        session.pause()
        status = "Reviewing capture completion — resume or finalize save."
    }

    func resumeFromCompletionReview() {
        guard active, pausedForReview, !finishing else { return }
        pausedForReview = false
        normalTrackingFrames = 0
        motionPose = nil
        motionTimestamp = nil
        status = "Resumed session " + (sessionIDString?.prefix(8) ?? "")
        let config = makeARConfiguration(for: activeSettings)
        session.run(config, options: []) // Keep world origin & anchors intact
    }

    func finalizeReviewedSession(reason: String = "operator") {
        pausedForReview = false
        stop(reason: reason)
    }

    func stop(reason: String) {
        guard active else { return }
        pausedForReview = false
        active = false
        finishing = true
        stopReason = reason
        if !previewRunning { session.pause() }
        if !frameGate.isOccupied { finalizeSession() }
    }

    private func optimalDistanceRange(for preset: CaptureProfile.PresetKind) -> ClosedRange<Double> {
        switch preset {
        case .detail: return 0.25...1.20
        case .machine: return 0.35...1.60
        case .room, .custom: return 0.55...2.80
        case .building: return 0.90...4.20
        }
    }

    private func unreadyMarkerTargets(from overlays: [LiveAprilTagOverlay] = []) -> [NextBestViewAdvisor.MarkerTarget] {
        let overlayPos = Dictionary(overlays.compactMap { ov in ov.sessionPoint.map { (ov.id, $0) } }, uniquingKeysWith: { a, _ in a })
        return tagReadiness.states.compactMap { (tid, st) in
            guard st.status == .detected || st.status == .insufficientObservations || st.status == .weakGeometry else {
                return nil
            }
            return NextBestViewAdvisor.MarkerTarget(
                id: tid,
                position: overlayPos[tid],
                status: st.status,
                qualityScore: st.qualityScore
            )
        }
    }

    func buildCompletionReport(roomCoverage: RoomCoverageSummary?) -> CaptureCompletionReport {
        var usedBytes: Int64 = 0
        if let root, let en = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles]) {
            for case let url as URL in en {
                if let vals = try? url.resourceValues(forKeys: [.fileSizeKey]), let sz = vals.fileSize {
                    usedBytes += Int64(sz)
                }
            }
        }
        var availBytes: Int64?
        if let docs = try? FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: false),
           let vals = try? docs.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]) {
            availBytes = vals.volumeAvailableCapacityForImportantUsage
        }
        return CaptureCompletionSummaryBuilder.build(
            spatialStats: cachedLocalStats,
            roomCoverage: roomCoverage,
            tagStatuses: tagReadiness.statuses,
            trackingInterruptionsCount: trackingInterruptionCount,
            lastTrackingInterruption: lastTrackingInterruptionReason,
            sessionStorageBytes: usedBytes,
            availableStorageBytes: availBytes,
            savedFramesCount: frames,
            skippedFramesCount: blurredFrames,
            warnings: qualityWarnings,
            activeTagProfileName: activeTagProfile.displayName
        )
    }

    func pausePreview() {
        previewRunning = false
        if !active && !finishing {
            frameGate.invalidate()
            displayThrottle.latest.liveTagOverlays = []
            displayThrottle.latest.visibleTags = []
            displayThrottle.flush()
            session.pause()
        }
    }

    private func finalizeSession() {
        frameGate.invalidate()
        displayThrottle.flush()
        guard let root, var info = manifest else {
            finishing = false
            return
        }
        info.state = stopReason.hasPrefix("error:") || frames == 0 ? "partial" : "complete"
        info.frame_count = frames
        info.stop_reason = stopReason
        do {
            try Self.writeJSON(info, to: root.appendingPathComponent("manifest.json"))
            status = "Saved \(frames) frames: \(root.lastPathComponent) (\(stopReason))"
            if info.state == "complete" {
                let completedRoot = root
                DispatchQueue.main.async { [weak self] in
                    self?.onSessionCompleted?(completedRoot)
                }
            }
        } catch { status = "Manifest finalization failed; committed frames remain recoverable." }
        manifest = nil
        self.root = nil
        finishing = false
        tracking = "Idle"
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        if !active && previewRunning {
            if case .normal = frame.camera.trackingState {
                updateTracking("Preview Ready")
                let now = frame.timestamp
                let guidanceInterval = settings.performance.guidanceSampleIntervalSec
                if let onGuidanceFrame, now - lastGuidanceSampleTime >= guidanceInterval {
                    lastGuidanceSampleTime = now
                    previewFrameCounter += 1
                    let details = observedSurfaceSampleDetails(frame, settings: settings.lidar)
                    onGuidanceFrame(details, frame.camera.transform, unreadyMarkerTargets(), optimalDistanceRange(for: activeProfile.preset), 0.0, previewFrameCounter)
                }
                let tagInterval = max(settings.performance.previewOverlayIntervalSec,
                                      1.0 / max(0.5, settings.aprilTag.detectionFrequencyHz))
                if let ticket = frameGate.reserve(timestamp: now, capture: false, overlayInterval: tagInterval) {
                    writer.async { [weak self] in
                        guard let self else { return }
                        let tf = try? self.detector.detect(frame.capturedImage)
                        let durationMs = self.detector.lastDetectionDurationMs
                        let overlays = tf.map { self.buildTagOverlays(from: $0, frame: frame) } ?? []
                        DispatchQueue.main.async {
                            let validEpoch = self.frameGate.finish(ticket)
                            if validEpoch && !self.active && self.previewRunning {
                                let T = frame.camera.transform
                                let camPos = SIMD3<Double>(Double(T.columns.3.x), Double(T.columns.3.y), Double(T.columns.3.z))
                                self.updateAdaptiveTagProfile(timestamp: now, tags: tf, overlays: overlays,
                                                              speed: 0, angularSpeed: 0, durationMs: durationMs, cameraPos: camPos)
                                self.displayThrottle.latest.liveTagOverlays = overlays
                                self.displayThrottle.latest.visibleTags = Array(Set(overlays.map(\.id))).sorted()
                                self.displayThrottle.schedule()
                            }
                            if self.finishing && !self.frameGate.isOccupied { self.finalizeSession() }
                        }
                    }
                }
            } else if case .limited(let reason) = frame.camera.trackingState {
                updateTracking("Limited: \(reason)")
            }
            return
        }
        guard active, !pausedForReview, let root else { return }
        let now = frame.timestamp
        if sessionStartTimestamp == nil { sessionStartTimestamp = now }
        if let sessionLimit = activeSettings.management.independentSessionDurationLimitSec,
           let startTs = sessionStartTimestamp, now - startTs >= sessionLimit {
            stop(reason: "session duration limit")
            return
        }

        let thermal = ProcessInfo.processInfo.thermalState
        var slowdown = 1.0
        var warnings: [String] = []
        switch thermal {
        case .critical:
            if activeSettings.management.safeRecordingTermination || activeSettings.management.thermalManagementPolicy == .strict {
                stop(reason: "thermal limit")
                return
            }
            warnings.append("Thermal state critical")
        case .serious:
            if activeSettings.management.thermalManagementPolicy == .strict {
                stop(reason: "thermal limit")
                return
            }
            if activeSettings.management.automaticRecordingSlowdown {
                slowdown = activeSettings.performance.thermalSlowdownMultiplier
                warnings.append("Thermal slowdown active (serious)")
            } else {
                warnings.append("Device thermal state serious")
            }
        case .fair:
            if activeSettings.management.automaticRecordingSlowdown {
                slowdown = min(1.5, activeSettings.performance.thermalSlowdownMultiplier)
            }
        case .nominal:
            break
        @unknown default:
            break
        }
        policy = CapturePolicy(settings: activeSettings, thermalSlowdownFactor: slowdown)

        if activeSettings.camera.exposureConsistencyDiagnostics {
            let expDur = frame.camera.exposureDuration
            let expOffset = frame.camera.exposureOffset
            if abs(expOffset) > 1.5 {
                warnings.append(String(format: "Exposure offset %.1f EV", expOffset))
            }
            if let prevDur = lastExposureDuration, prevDur > 0,
               (expDur / prevDur > 2.5 || prevDur / max(expDur, 1e-6) > 2.5) {
                warnings.append("Exposure duration shift detected")
            }
        }

        if now - lastStorageCheck >= 2.0 {
            lastStorageCheck = now
            if let values = try? root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
               let bytes = values.volumeAvailableCapacityForImportantUsage {
                refreshStorageEstimate(availableBytesOverride: bytes)
                let minBytes = Int64(activeSettings.management.minimumAvailableStorageMiB) * 1024 * 1024
                if bytes < minBytes && activeSettings.management.safeRecordingTermination {
                    stop(reason: "low storage")
                    return
                } else if bytes < minBytes * 2 {
                    warnings.append("Low storage remaining")
                }
            }
        }
        if activeSettings.management.captureQualityWarnings {
            displayThrottle.latest.qualityWarnings = warnings
        } else {
            displayThrottle.latest.qualityWarnings = []
        }

        let guidanceInterval = activeSettings.performance.guidanceSampleIntervalSec * slowdown
        if let onGuidanceFrame, now - lastGuidanceSampleTime >= guidanceInterval {
            lastGuidanceSampleTime = now
            previewFrameCounter += 1
            let details = observedSurfaceSampleDetails(frame, settings: activeSettings.lidar)
            onGuidanceFrame(details, frame.camera.transform, unreadyMarkerTargets(from: liveTagOverlays),
                            optimalDistanceRange(for: activeProfile.preset), lastAngularSpeed, previewFrameCounter)
        }
        switch frame.camera.trackingState {
        case .normal:
            updateTracking("Normal")
            inLimitedTracking = false
            normalTrackingFrames += 1
        case .limited(let reason):
            let reasonStr = "\(reason)"
            updateTracking("Limited: \(reasonStr)")
            if !inLimitedTracking && frames > 0 {
                inLimitedTracking = true
                trackingInterruptionCount += 1
                lastTrackingInterruptionReason = reasonStr
            }
            normalTrackingFrames = 0
            motionPose = nil; motionTimestamp = nil
            return
        case .notAvailable:
            updateTracking("Unavailable")
            if !inLimitedTracking && frames > 0 {
                inLimitedTracking = true
                trackingInterruptionCount += 1
                lastTrackingInterruptionReason = "Tracking unavailable"
            }
            normalTrackingFrames = 0
            motionPose = nil; motionTimestamp = nil
            return
        @unknown default:
            updateTracking("Unknown")
            normalTrackingFrames = 0
            motionPose = nil; motionTimestamp = nil
            return
        }
        let pose = frame.camera.transform
        var shouldCapture = false
        var speed = 0.0
        var angularSpeed = 0.0
        if normalTrackingFrames < 3 {
            updateGuidance("Stabilizing ARKit tracking...")
            motionPose = pose; motionTimestamp = now
        } else if let previous = motionPose, let previousTime = motionTimestamp {
            let dt = now - previousTime
            if dt >= 0.10 {
                motionPose = pose; motionTimestamp = now
                // Discontinuous timestamps invalidate the velocity estimate.
                if dt > 1 {
                    updateGuidance("Waiting for stable motion")
                } else {
                    speed = Double(poseDistance(previous, pose)) / dt
                    angularSpeed = poseAngle(previous, pose) / dt
                    lastAngularSpeed = angularSpeed
                    let decision = policy.decide(elapsed: now - lastTimestamp,
                        translation: lastPose.map { Double(poseDistance($0, pose)) } ?? 0,
                        rotation: lastPose.map { poseAngle($0, pose) } ?? 0,
                        speed: speed, angularSpeed: angularSpeed, first: lastPose == nil)
                    updateGuidance(decision.reason)
                    shouldCapture = now - lastAttempt >= policy.minimumInterval && decision.capture
                }
            }
        } else {
            motionPose = pose; motionTimestamp = now
        }
        let overlayInterval = max(activeSettings.performance.previewOverlayIntervalSec,
                                  1.0 / max(0.5, activeSettings.aprilTag.detectionFrequencyHz)) * slowdown
        guard let ticket = frameGate.reserve(timestamp: now, capture: shouldCapture, overlayInterval: overlayInterval) else { return }
        if !shouldCapture {
            writer.async { [weak self] in
                guard let self else { return }
                let tf = try? self.detector.detect(frame.capturedImage)
                let durationMs = self.detector.lastDetectionDurationMs
                let overlays = tf.map { self.buildTagOverlays(from: $0, frame: frame) } ?? []
                DispatchQueue.main.async {
                    let validEpoch = self.frameGate.finish(ticket)
                    if validEpoch && self.active {
                        let camPos = SIMD3<Double>(Double(pose.columns.3.x), Double(pose.columns.3.y), Double(pose.columns.3.z))
                        self.updateAdaptiveTagProfile(timestamp: now, tags: tf, overlays: overlays,
                                                      speed: speed, angularSpeed: angularSpeed,
                                                      durationMs: durationMs, cameraPos: camPos)
                        self.displayThrottle.latest.liveTagOverlays = overlays
                        self.displayThrottle.schedule()
                    }
                    if self.finishing && !self.frameGate.isOccupied { self.finalizeSession() }
                }
            }
            return
        }
        lastAttempt = now
        lastExposureDuration = frame.camera.exposureDuration
        let capturedPolicy = policy
        let capturedSettings = activeSettings
        let index = displayThrottle.latest.frames
        let segDuration = capturedSettings.management.maximumSegmentDurationSec
        let segFramesLimit = capturedSettings.management.maximumFramesPerSegment
        if let start = segmentStart, now - start >= segDuration || segmentFrames >= segFramesLimit {
            segmentIndex += 1
            segmentNumber = segmentIndex + 1
            segmentStart = nil
            segmentFrames = 0
        }
        if segmentStart == nil { segmentStart = now }
        let segment = root.appendingPathComponent(String(format: "segment_%06d", segmentIndex), isDirectory: true)
        writer.async { [weak self] in
            guard let self else { return }
            let result: Result<(CaptureResult?, [LiveAprilTagOverlay]?, NativeTagFrame?, Double), Error> = Result {
                let sharpness = try imageSharpness(frame.capturedImage)
                let tags = try self.detector.detect(frame.capturedImage)
                let durationMs = self.detector.lastDetectionDurationMs
                let overlays = ticket.includeOverlay ? self.buildTagOverlays(from: tags, frame: frame) : nil
                guard capturedPolicy.accepts(sharpness: sharpness, tagsDetected: tags.detections.count) else {
                    return (nil, overlays, tags, durationMs)
                }
                try FileManager.default.createDirectory(at: segment, withIntermediateDirectories: true)
                let saved = try self.persist(frame: frame, tags: tags, root: segment, index: index,
                                             sharpness: sharpness, speed: speed, angularSpeed: angularSpeed,
                                             mode: capturedPolicy.mode.rawValue, captureSettings: capturedSettings)
                return (saved, overlays, tags, durationMs)
            }
            DispatchQueue.main.async {
                let validEpoch = self.frameGate.finish(ticket)
                if validEpoch {
                    switch result {
                    case .success((let saved, let overlays, let tags, let durationMs)):
                        let camPosD = SIMD3<Double>(Double(pose.columns.3.x), Double(pose.columns.3.y), Double(pose.columns.3.z))
                        self.updateAdaptiveTagProfile(timestamp: now, tags: tags, overlays: overlays,
                                                      speed: speed, angularSpeed: angularSpeed,
                                                      durationMs: durationMs, cameraPos: camPosD)
                        if let overlays {
                            self.displayThrottle.latest.liveTagOverlays = overlays
                        }
                        if let saved {
                            self.displayThrottle.latest.frames += 1
                            self.segmentFrames += 1
                            self.lastTimestamp = now
                            self.lastPose = pose
                            self.displayThrottle.latest.visibleTags = saved.ids
                            self.displayThrottle.latest.seenTags.formUnion(saved.ids)
                            let camPos = SIMD3<Float>(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
                            if capturedSettings.aprilTag.automaticMarkerReadiness {
                                self.tagReadiness.record(observations: saved.observations, cameraPosition: camPos)
                                self.displayThrottle.latest.tagCounts = self.tagReadiness.counts
                                self.displayThrottle.latest.markerStatuses = self.tagReadiness.statuses
                                self.displayThrottle.latest.baselineReadyTags = self.tagReadiness.readyCount
                            } else {
                                var nextCounts = self.displayThrottle.latest.tagCounts
                                var nextStatuses = self.displayThrottle.latest.markerStatuses
                                for id in saved.ids {
                                    nextCounts[id, default: 0] += 1
                                    nextStatuses[id] = .detected
                                }
                                self.displayThrottle.latest.tagCounts = nextCounts
                                self.displayThrottle.latest.markerStatuses = nextStatuses
                            }
                            if let preview = saved.coveragePreview {
                                self.displayThrottle.latest.coveragePreview = preview
                            }
                            self.cachedIncompleteTargets = saved.incompleteTargets
                            self.cachedLocalStats = saved.localStats
                            let T_cam = pose
                            let camPosNBV = SIMD3<Double>(Double(T_cam.columns.3.x), Double(T_cam.columns.3.y), Double(T_cam.columns.3.z))
                            let camFwd = SIMD3<Double>(Double(-T_cam.columns.2.x), Double(-T_cam.columns.2.y), Double(-T_cam.columns.2.z))
                            let camUp = SIMD3<Double>(Double(T_cam.columns.1.x), Double(T_cam.columns.1.y), Double(T_cam.columns.1.z))
                            self.displayThrottle.latest.localNextBestView = NextBestViewAdvisor.recommend(
                                cameraPosition: camPosNBV,
                                cameraForward: camFwd,
                                cameraUp: camUp,
                                targets: saved.incompleteTargets,
                                unreadyMarkers: self.unreadyMarkerTargets(from: self.displayThrottle.latest.liveTagOverlays),
                                optimalDistanceRangeM: self.optimalDistanceRange(for: self.activeProfile.preset),
                                excessiveAngularMotion: angularSpeed > 40.0
                            )
                        } else {
                            self.displayThrottle.latest.blurredFrames += 1
                            self.displayThrottle.latest.guidance = "Low image detail / possible blur"
                        }
                        self.displayThrottle.schedule()
                    case .failure(let error):
                        self.stopReason = "error: " + error.localizedDescription
                        if self.active { self.stop(reason: self.stopReason) }
                    }
                }
                if self.finishing && !self.frameGate.isOccupied { self.finalizeSession() }
            }
        }
    }

    private func updateTracking(_ value: String) {
        if tracking != value { tracking = value }
    }

    private func updateGuidance(_ value: String) {
        if displayThrottle.latest.guidance != value {
            displayThrottle.latest.guidance = value
            displayThrottle.schedule()
        }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        trackingInterruptionCount += 1
        lastTrackingInterruptionReason = "AR session interrupted"
        if !pausedForReview {
            stop(reason: "AR interruption")
        }
    }
    func session(_ session: ARSession, didFailWithError error: Error) {
        stop(reason: "error: " + error.localizedDescription)
    }

    private func persist(frame: ARFrame, tags: NativeTagFrame, root: URL, index: Int, sharpness: Double,
                         speed: Double, angularSpeed: Double, mode: String, captureSettings: CaptureSettings) throws -> CaptureResult {
        let name = String(format: "frame_%08d", index)
        let staging = root.appendingPathComponent("." + name + ".tmp", isDirectory: true)
        let target = root.appendingPathComponent(name, isDirectory: true)
        let fm = FileManager.default
        try fm.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: staging) }
        let rgb = frame.capturedImage
        try Self.writeJSON(tags, to: staging.appendingPathComponent("apriltags.json"))
        let image = CIImage(cvPixelBuffer: rgb)
        let jpegQuality = captureSettings.camera.jpegCompressionQuality
        guard let color = CGColorSpace(name: CGColorSpace.sRGB),
              let jpeg = context.jpegRepresentation(of: image, colorSpace: color,
                  options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): jpegQuality]) else {
            throw CaptureError.encoding
        }
        try jpeg.write(to: staging.appendingPathComponent("rgb.jpg"), options: .atomic)
        var depthInfo: Raster?
        var confidenceInfo: Raster?
        var smoothedDepthInfo: Raster?
        var smoothedConfidenceInfo: Raster?
        var depthVariant = "none"
        let rawDepth = frame.sceneDepth
        let smoothDepth = frame.smoothedSceneDepth
        if captureSettings.lidar.recordRawDepth, let depth = rawDepth ?? smoothDepth {
            depthInfo = try Self.writeRaster(depth.depthMap, expected: kCVPixelFormatType_DepthFloat32,
                                             bytesPerPixel: 4, name: "depth.f32le", folder: staging)
            if let confidence = depth.confidenceMap {
                confidenceInfo = try Self.writeRaster(confidence, expected: kCVPixelFormatType_OneComponent8,
                                                      bytesPerPixel: 1, name: "confidence.u8", folder: staging)
            }
            depthVariant = rawDepth != nil ? "raw" : "smoothed"
            if captureSettings.lidar.recordSmoothedDepth, let sm = smoothDepth {
                smoothedDepthInfo = try Self.writeRaster(sm.depthMap, expected: kCVPixelFormatType_DepthFloat32,
                                                         bytesPerPixel: 4, name: "smoothed_depth.f32le", folder: staging)
                if let smConf = sm.confidenceMap {
                    smoothedConfidenceInfo = try Self.writeRaster(smConf, expected: kCVPixelFormatType_OneComponent8,
                                                                  bytesPerPixel: 1, name: "smoothed_confidence.u8", folder: staging)
                }
                depthVariant = "raw+smoothed"
            }
        } else if captureSettings.lidar.recordSmoothedDepth, let depth = smoothDepth ?? rawDepth {
            depthInfo = try Self.writeRaster(depth.depthMap, expected: kCVPixelFormatType_DepthFloat32,
                                             bytesPerPixel: 4, name: "depth.f32le", folder: staging)
            if let confidence = depth.confidenceMap {
                confidenceInfo = try Self.writeRaster(confidence, expected: kCVPixelFormatType_OneComponent8,
                                                      bytesPerPixel: 1, name: "confidence.u8", folder: staging)
            }
            depthVariant = smoothDepth != nil ? "smoothed" : "raw"
        }
        let k = frame.camera.intrinsics
        let t = frame.camera.transform
        let meta = FrameMetadata(index: index, timestamp_s: frame.timestamp,
            rgb_width: CVPixelBufferGetWidth(rgb), rgb_height: CVPixelBufferGetHeight(rgb),
            intrinsics: (0..<3).map { r in (0..<3).map { c in Double(k[c][r]) } },
            T_arkit_camera: (0..<4).map { r in (0..<4).map { c in Double(t[c][r]) } },
            depth: depthInfo, confidence: confidenceInfo,
            smoothed_depth: smoothedDepthInfo, smoothed_confidence: smoothedConfidenceInfo,
            depth_variant: depthVariant,
            tracking: "normal",
            quality: FrameQuality(mode: mode, sharpness: sharpness, speed_m_s: speed,
                                  angular_speed_deg_s: angularSpeed,
                                  exposure_duration_s: frame.camera.exposureDuration,
                                  exposure_offset_ev: Double(frame.camera.exposureOffset)))
        try Self.writeJSON(meta, to: staging.appendingPathComponent("frame.json"))
        // Same-volume directory rename is the frame commit boundary.
        try fm.moveItem(at: staging, to: target)
        let camera = SIMD3(t.columns.3.x, t.columns.3.y, t.columns.3.z)
        let details = observedSurfaceSampleDetails(frame, settings: captureSettings.lidar)
        let preview = coverage.record(
            details: details,
            camera: camera,
            sharpness: sharpness,
            photographicFrame: true,
            frameIndex: index
        )
        let incomplete = coverage.incompleteCells(limit: 48).map { (pt, m) in
            NextBestViewAdvisor.SurfaceTarget(
                center: SIMD3<Double>(pt),
                normal: nil,
                observationCount: m.observationCount,
                isExpectedMissing: false,
                viewingAngleDiversityDeg: m.viewingAngleDiversityDeg,
                targetLabel: "observed region"
            )
        }
        let obs = buildMarkerObservations(from: tags, frame: frame)
        return CaptureResult(
            ids: Array(Set(tags.detections.map(\.id))).sorted(),
            observations: obs,
            coveragePreview: preview,
            incompleteTargets: incomplete,
            localStats: coverage.summaryStats
        )
    }

    static func writeRaster(_ pixel: CVPixelBuffer, expected: OSType,
                                    bytesPerPixel: Int, name: String, folder: URL) throws -> Raster {
        guard CVPixelBufferGetPixelFormatType(pixel) == expected,
              !CVPixelBufferIsPlanar(pixel) else { throw CaptureError.pixelFormat }
        guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else {
            throw CaptureError.pixelFormat
        }
        defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
        let width = CVPixelBufferGetWidth(pixel), height = CVPixelBufferGetHeight(pixel)
        let stride = CVPixelBufferGetBytesPerRow(pixel), row = width * bytesPerPixel
        guard let base = CVPixelBufferGetBaseAddress(pixel), stride >= row else {
            throw CaptureError.pixelFormat
        }
        var data = Data(capacity: row * height)
        for y in 0..<height {
            data.append(base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self), count: row)
        }
        try data.write(to: folder.appendingPathComponent(name), options: .atomic)
        return Raster(file: name, width: width, height: height, bytes_per_pixel: bytesPerPixel)
    }

    static func writeJSON<T: Encodable>(_ value: T, to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(value).write(to: url, options: .atomic)
    }
}

private enum CaptureError: Error { case encoding, pixelFormat }
private struct Manifest: Codable {
    let schema_version: Int
    let session_id, label, created_at, device_model, os_version: String
    let lidar_enabled: Bool
    var state: String
    var frame_count: Int
    var stop_reason: String?
    let capture_settings: CaptureSettings?
}
struct Raster: Codable {
    let file: String
    let width, height, bytes_per_pixel: Int
}
private struct FrameMetadata: Codable {
    let index: Int
    let timestamp_s: Double
    let rgb_width, rgb_height: Int
    let intrinsics, T_arkit_camera: [[Double]]
    let depth, confidence: Raster?
    let smoothed_depth, smoothed_confidence: Raster?
    let depth_variant: String?
    let tracking: String
    let quality: FrameQuality
}
private struct FrameQuality: Codable {
    let mode: String
    let sharpness, speed_m_s, angular_speed_deg_s: Double
    let exposure_duration_s: Double?
    let exposure_offset_ev: Double?
}
private struct CaptureResult {
    let ids: [Int]
    let observations: [TagReadinessTracker.MarkerObservation]
    let coveragePreview: CoverageProgress.Preview?
    let incompleteTargets: [NextBestViewAdvisor.SurfaceTarget]
    let localStats: SpatialCoverageStats
}
