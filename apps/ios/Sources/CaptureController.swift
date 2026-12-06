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
    var baselineReadyTags = 0
    var coveragePreview = CoverageProgress.Preview()
    var liveTagOverlays: [LiveAprilTagOverlay] = []
}

/// Capture state and ARSession delegate callbacks are on main; coverage evidence stays on the writer.
/// At most one frame is retained by the serial disk writer.
final class CaptureController: NSObject, ObservableObject, ARSessionDelegate {
    let session = ARSession()
    let supported = ARWorldTrackingConfiguration.isSupported
    let lidarAvailable = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    @Published private(set) var active = false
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
    @Published private(set) var baselineReadyTags = 0
    var onSessionCompleted: ((URL) -> Void)?
    private var tagReadiness = TagReadinessTracker()
    private var frameGate = TagFrameGate()
    private var displayThrottle: TagDisplayThrottle<CaptureDisplayState>!
    private var normalTrackingFrames = 0
    private var policy = CapturePolicy()
    private var lastPose: simd_float4x4?
    private var motionPose: simd_float4x4?
    private var motionTimestamp: Double?
    private var lastAttempt = -Double.infinity
    private var coverage = CoverageProgress()
    private let minimumFreeBytes: Int64 = 512 * 1024 * 1024
    @Published private(set) var sessionIDString: String?
    @Published private(set) var liveTagOverlays: [LiveAprilTagOverlay] = []
    private var previewRunning = false
    private var previewFrameCounter = 0
    private var lastGuidanceSampleTime = -Double.infinity
    var onGuidanceFrame: (([SIMD3<Float>], simd_float4x4, Int) -> Void)?

    override init() {
        super.init()
        displayThrottle = TagDisplayThrottle(initial: CaptureDisplayState(), interval: 0.25) { [weak self] state in
            guard let self else { return }
            if self.frames != state.frames { self.frames = state.frames }
            if self.blurredFrames != state.blurredFrames { self.blurredFrames = state.blurredFrames }
            if self.guidance != state.guidance { self.guidance = state.guidance }
            if self.visibleTags != state.visibleTags { self.visibleTags = state.visibleTags }
            if self.seenTags != state.seenTags { self.seenTags = state.seenTags }
            if self.tagCounts != state.tagCounts { self.tagCounts = state.tagCounts }
            if self.baselineReadyTags != state.baselineReadyTags { self.baselineReadyTags = state.baselineReadyTags }
            if self.coveragePreview != state.coveragePreview { self.coveragePreview = state.coveragePreview }
            if self.liveTagOverlays != state.liveTagOverlays { self.liveTagOverlays = state.liveTagOverlays }
        }
        session.delegate = self
        session.delegateQueue = .main
    }

    func preparePreviewIfNeeded() {
        guard supported, !active, !finishing, !previewRunning else { return }
        previewRunning = true
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = []
        if lidarAvailable { config.frameSemantics.insert(.sceneDepth) }
        tracking = "Initializing"
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    func resetTrackingForRecalibration() {
        guard supported, !active, !finishing else { return }
        frameGate.invalidate()
        previewRunning = true
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = []
        if lidarAvailable { config.frameSemantics.insert(.sceneDepth) }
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
            let id = UUID().uuidString
            sessionIDString = id
            let url = docs.appendingPathComponent(id + ".scanmerge", isDirectory: true)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
            let info = Manifest(schema_version: 2, session_id: id, label: label,
                                created_at: ISO8601DateFormatter().string(from: Date()),
                                device_model: UIDevice.current.model,
                                os_version: UIDevice.current.systemVersion,
                                lidar_enabled: lidarAvailable, state: "recording",
                                frame_count: 0, stop_reason: nil)
            try Self.writeJSON(info, to: url.appendingPathComponent("manifest.json"))
            root = url
            manifest = info
            policy.mode = mode
            lastPose = nil
            motionPose = nil
            motionTimestamp = nil
            lastAttempt = -.infinity
            // Enqueue before running ARKit so the first frame uses a fresh evidence map.
            writer.async { [weak self] in self?.coverage.reset() }
            frameGate.invalidate()
            tagReadiness.reset()
            displayThrottle.latest = CaptureDisplayState(guidance: "Move slowly and capture shared tags")
            displayThrottle.flush()
            normalTrackingFrames = 0
            segmentIndex = 0
            segmentNumber = 1
            segmentStart = nil
            segmentFrames = 0
            lastTimestamp = -.infinity
            active = true
            tracking = "Initializing"
            status = "Recording independent session " + id.prefix(8)
            let config = ARWorldTrackingConfiguration()
            config.worldAlignment = .gravity
            config.planeDetection = []
            if lidarAvailable { config.frameSemantics.insert(.sceneDepth) }
            // No AR mesh reconstruction: avoid retaining an entire room mesh.
            let runOptions: ARSession.RunOptions = (preserveWorldTracking && previewRunning)
                ? [] : [.resetTracking, .removeExistingAnchors]
            previewRunning = true
            session.run(config, options: runOptions)
        } catch { status = "Start failed: " + error.localizedDescription }
    }

    func stop(reason: String) {
        guard active else { return }
        active = false
        finishing = true
        stopReason = reason
        if !previewRunning { session.pause() }
        if !frameGate.isOccupied { finalizeSession() }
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
                if let onGuidanceFrame, now - lastGuidanceSampleTime >= 0.22 {
                    lastGuidanceSampleTime = now
                    previewFrameCounter += 1
                    let samples = Array(observedSurfaceSamples(frame).values)
                    onGuidanceFrame(samples, frame.camera.transform, previewFrameCounter)
                }
                if let ticket = frameGate.reserve(timestamp: now, capture: false, overlayInterval: 0.28) {
                    writer.async { [weak self] in
                        guard let self else { return }
                        let overlays: [LiveAprilTagOverlay]
                        if let tf = try? self.detector.detect(frame.capturedImage) {
                            overlays = self.buildTagOverlays(from: tf, frame: frame)
                        } else {
                            overlays = []
                        }
                        DispatchQueue.main.async {
                            let validEpoch = self.frameGate.finish(ticket)
                            if validEpoch && !self.active && self.previewRunning {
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
        guard active, let root else { return }
        let now = frame.timestamp
        if let onGuidanceFrame, now - lastGuidanceSampleTime >= 0.22 {
            lastGuidanceSampleTime = now
            previewFrameCounter += 1
            let samples = Array(observedSurfaceSamples(frame).values)
            onGuidanceFrame(samples, frame.camera.transform, previewFrameCounter)
        }
        switch frame.camera.trackingState {
        case .normal:
            updateTracking("Normal")
            normalTrackingFrames += 1
        case .limited(let reason):
            updateTracking("Limited: \(reason)")
            normalTrackingFrames = 0
            motionPose = nil; motionTimestamp = nil
            return
        case .notAvailable:
            updateTracking("Unavailable")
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
                    let decision = policy.decide(elapsed: now - lastTimestamp,
                        translation: lastPose.map { Double(poseDistance($0, pose)) } ?? 0,
                        rotation: lastPose.map { poseAngle($0, pose) } ?? 0,
                        speed: speed, angularSpeed: angularSpeed, first: lastPose == nil)
                    updateGuidance(decision.reason)
                    shouldCapture = now - lastAttempt >= 0.25 && decision.capture
                }
            }
        } else {
            motionPose = pose; motionTimestamp = now
        }
        if shouldCapture {
            if ProcessInfo.processInfo.thermalState == .critical {
                stop(reason: "thermal limit")
                return
            }
            if let values = try? root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
               let bytes = values.volumeAvailableCapacityForImportantUsage, bytes < minimumFreeBytes {
                stop(reason: "low storage")
                return
            }
        }
        guard let ticket = frameGate.reserve(timestamp: now, capture: shouldCapture, overlayInterval: 0.35) else { return }
        if !shouldCapture {
            writer.async { [weak self] in
                guard let self else { return }
                let overlays: [LiveAprilTagOverlay]
                if let tf = try? self.detector.detect(frame.capturedImage) {
                    overlays = self.buildTagOverlays(from: tf, frame: frame)
                } else {
                    overlays = []
                }
                DispatchQueue.main.async {
                    let validEpoch = self.frameGate.finish(ticket)
                    if validEpoch && self.active {
                        self.displayThrottle.latest.liveTagOverlays = overlays
                        self.displayThrottle.schedule()
                    }
                    if self.finishing && !self.frameGate.isOccupied { self.finalizeSession() }
                }
            }
            return
        }
        lastAttempt = now
        let capturedPolicy = policy
        let index = displayThrottle.latest.frames
        if let start = segmentStart, now - start >= segmentDuration || segmentFrames >= maxSegmentFrames {
            segmentIndex += 1
            segmentNumber = segmentIndex + 1
            segmentStart = nil
            segmentFrames = 0
        }
        if segmentStart == nil { segmentStart = now }
        let segment = root.appendingPathComponent(String(format: "segment_%06d", segmentIndex), isDirectory: true)
        writer.async { [weak self] in
            guard let self else { return }
            let result: Result<(CaptureResult?, [LiveAprilTagOverlay]?), Error> = Result {
                let sharpness = try imageSharpness(frame.capturedImage)
                let tags = try self.detector.detect(frame.capturedImage)
                let overlays = ticket.includeOverlay ? self.buildTagOverlays(from: tags, frame: frame) : nil
                guard capturedPolicy.accepts(sharpness: sharpness, tagsDetected: tags.detections.count) else {
                    return (nil, overlays)
                }
                try FileManager.default.createDirectory(at: segment, withIntermediateDirectories: true)
                let saved = try self.persist(frame: frame, tags: tags, root: segment, index: index,
                                             sharpness: sharpness, speed: speed, angularSpeed: angularSpeed,
                                             mode: capturedPolicy.mode.rawValue)
                return (saved, overlays)
            }
            DispatchQueue.main.async {
                let validEpoch = self.frameGate.finish(ticket)
                if validEpoch {
                    switch result {
                    case .success((let saved, let overlays)):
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
                            self.tagReadiness.record(tagIDs: saved.ids, cameraPosition: camPos)
                            self.displayThrottle.latest.tagCounts = self.tagReadiness.counts
                            self.displayThrottle.latest.baselineReadyTags = self.tagReadiness.readyCount
                            if let preview = saved.coveragePreview {
                                self.displayThrottle.latest.coveragePreview = preview
                            }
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

    func sessionWasInterrupted(_ session: ARSession) { stop(reason: "AR interruption") }
    func session(_ session: ARSession, didFailWithError error: Error) {
        stop(reason: "error: " + error.localizedDescription)
    }

    private func persist(frame: ARFrame, tags: NativeTagFrame, root: URL, index: Int, sharpness: Double,
                         speed: Double, angularSpeed: Double, mode: String) throws -> CaptureResult {
        let name = String(format: "frame_%08d", index)
        let staging = root.appendingPathComponent("." + name + ".tmp", isDirectory: true)
        let target = root.appendingPathComponent(name, isDirectory: true)
        let fm = FileManager.default
        try fm.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: staging) }
        let rgb = frame.capturedImage
        try Self.writeJSON(tags, to: staging.appendingPathComponent("apriltags.json"))
        let image = CIImage(cvPixelBuffer: rgb)
        guard let color = CGColorSpace(name: CGColorSpace.sRGB),
              let jpeg = context.jpegRepresentation(of: image, colorSpace: color,
                  options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.98]) else {
            throw CaptureError.encoding
        }
        try jpeg.write(to: staging.appendingPathComponent("rgb.jpg"), options: .atomic)
        var depthInfo: Raster?
        var confidenceInfo: Raster?
        if let depth = frame.sceneDepth {
            depthInfo = try Self.writeRaster(depth.depthMap, expected: kCVPixelFormatType_DepthFloat32,
                                             bytesPerPixel: 4, name: "depth.f32le", folder: staging)
            if let confidence = depth.confidenceMap {
                confidenceInfo = try Self.writeRaster(confidence, expected: kCVPixelFormatType_OneComponent8,
                                                      bytesPerPixel: 1, name: "confidence.u8", folder: staging)
            }
        }
        let k = frame.camera.intrinsics
        let t = frame.camera.transform
        let meta = FrameMetadata(index: index, timestamp_s: frame.timestamp,
            rgb_width: CVPixelBufferGetWidth(rgb), rgb_height: CVPixelBufferGetHeight(rgb),
            intrinsics: (0..<3).map { r in (0..<3).map { c in Double(k[c][r]) } },
            T_arkit_camera: (0..<4).map { r in (0..<4).map { c in Double(t[c][r]) } },
            depth: depthInfo, confidence: confidenceInfo, tracking: "normal",
            quality: FrameQuality(mode: mode, sharpness: sharpness, speed_m_s: speed,
                                  angular_speed_deg_s: angularSpeed))
        try Self.writeJSON(meta, to: staging.appendingPathComponent("frame.json"))
        // Same-volume directory rename is the frame commit boundary.
        try fm.moveItem(at: staging, to: target)
        let camera = SIMD3(t.columns.3.x, t.columns.3.y, t.columns.3.z)
        let preview = coverage.record(observedSurfaceSamples(frame), camera: camera, frameIndex: index)
        return CaptureResult(ids: Array(Set(tags.detections.map(\.id))).sorted(), coveragePreview: preview)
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
    let tracking: String
    let quality: FrameQuality
}
private struct FrameQuality: Codable {
    let mode: String
    let sharpness, speed_m_s, angular_speed_deg_s: Double
}
private struct CaptureResult {
    let ids: [Int]
    let coveragePreview: CoverageProgress.Preview?
}
