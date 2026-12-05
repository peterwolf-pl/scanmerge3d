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
    private var busy = false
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
    private var tagPositions: [Int: [SIMD3<Float>]] = [:]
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
    private var lastTagDetectTime = -Double.infinity
    private var tagPreviewBusy = false
    var onGuidanceFrame: (([SIMD3<Float>], simd_float4x4, Int) -> Void)?

    override init() {
        super.init()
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
            frames = 0
            policy.mode = mode
            lastPose = nil
            motionPose = nil
            motionTimestamp = nil
            lastAttempt = -.infinity
            blurredFrames = 0
            coveragePreview = CoverageProgress.Preview()
            // Enqueue before running ARKit so the first frame uses a fresh evidence map.
            writer.async { [weak self] in self?.coverage.reset() }
            tagCounts = [:]
            baselineReadyTags = 0
            tagPositions = [:]
            normalTrackingFrames = 0
            guidance = "Move slowly and capture shared tags"
            visibleTags = []
            seenTags = []
            segmentIndex = 0
            segmentNumber = 1
            segmentStart = nil
            segmentFrames = 0
            lastTimestamp = -.infinity
            busy = false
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
        if !busy { finalizeSession() }
    }

    func pausePreview() {
        previewRunning = false
        if !active && !finishing {
            session.pause()
        }
    }

    private func finalizeSession() {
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
                if !tagPreviewBusy && now - lastTagDetectTime >= 0.28 {
                    tagPreviewBusy = true
                    lastTagDetectTime = now
                    writer.async { [weak self] in
                        guard let self else { return }
                        let overlays: [LiveAprilTagOverlay]
                        if let tf = try? self.detector.detect(frame.capturedImage) {
                            overlays = self.buildTagOverlays(from: tf, frame: frame)
                        } else {
                            overlays = []
                        }
                        DispatchQueue.main.async {
                            self.tagPreviewBusy = false
                            self.liveTagOverlays = overlays
                            self.visibleTags = Array(Set(overlays.map(\.id))).sorted()
                        }
                    }
                }
            } else if case .limited(let reason) = frame.camera.trackingState {
                updateTracking("Limited: \(reason)")
            }
            return
        }
        guard active, let root else { return }
        if let onGuidanceFrame, frame.timestamp - lastGuidanceSampleTime >= 0.22 {
            lastGuidanceSampleTime = frame.timestamp
            previewFrameCounter += 1
            let samples = Array(observedSurfaceSamples(frame).values)
            onGuidanceFrame(samples, frame.camera.transform, previewFrameCounter)
        }
        if !tagPreviewBusy && !busy && frame.timestamp - lastTagDetectTime >= 0.35 {
            tagPreviewBusy = true
            lastTagDetectTime = frame.timestamp
            writer.async { [weak self] in
                guard let self else { return }
                let overlays: [LiveAprilTagOverlay]
                if let tf = try? self.detector.detect(frame.capturedImage) {
                    overlays = self.buildTagOverlays(from: tf, frame: frame)
                } else {
                    overlays = []
                }
                DispatchQueue.main.async {
                    self.tagPreviewBusy = false
                    self.liveTagOverlays = overlays
                }
            }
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
        guard normalTrackingFrames >= 3 else {
            updateGuidance("Stabilizing ARKit tracking...")
            motionPose = frame.camera.transform; motionTimestamp = frame.timestamp
            return
        }
        let pose = frame.camera.transform
        let now = frame.timestamp
        guard let previous = motionPose, let previousTime = motionTimestamp else {
            motionPose = pose; motionTimestamp = now
            return
        }
        let dt = now - previousTime
        guard dt >= 0.10 else { return }
        motionPose = pose; motionTimestamp = now
        // Discontinuous timestamps invalidate the velocity estimate.
        guard dt <= 1 else { updateGuidance("Waiting for stable motion"); return }
        let speed = Double(poseDistance(previous, pose)) / dt
        let angularSpeed = poseAngle(previous, pose) / dt
        let decision = policy.decide(elapsed: now-lastTimestamp,
            translation: lastPose.map { Double(poseDistance($0, pose)) } ?? 0,
            rotation: lastPose.map { poseAngle($0, pose) } ?? 0,
            speed: speed, angularSpeed: angularSpeed, first: lastPose == nil)
        updateGuidance(decision.reason)
        guard !busy, now-lastAttempt >= 0.25, decision.capture else { return }
        if ProcessInfo.processInfo.thermalState == .critical {
            stop(reason: "thermal limit")
            return
        }
        if let values = try? root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let bytes = values.volumeAvailableCapacityForImportantUsage, bytes < minimumFreeBytes {
            stop(reason: "low storage")
            return
        }
        busy = true
        lastAttempt = frame.timestamp
        let capturedPolicy = policy
        let index = frames
        if let start = segmentStart, frame.timestamp - start >= segmentDuration || segmentFrames >= maxSegmentFrames {
            segmentIndex += 1
            segmentNumber = segmentIndex + 1
            segmentStart = nil
            segmentFrames = 0
        }
        if segmentStart == nil { segmentStart = frame.timestamp }
        let segment = root.appendingPathComponent(String(format: "segment_%06d", segmentIndex), isDirectory: true)
        writer.async { [weak self] in
            guard let self else { return }
            let result: Result<CaptureResult?, Error> = Result {
                let sharpness = try imageSharpness(frame.capturedImage)
                let tags = try self.detector.detect(frame.capturedImage)
                guard capturedPolicy.accepts(sharpness: sharpness, tagsDetected: tags.detections.count) else { return nil }
                try FileManager.default.createDirectory(at: segment, withIntermediateDirectories: true)
                return try self.persist(frame: frame, tags: tags, root: segment, index: index,
                                        sharpness: sharpness, speed: speed, angularSpeed: angularSpeed,
                                        mode: capturedPolicy.mode.rawValue)
            }
            DispatchQueue.main.async {
                self.busy = false
                switch result {
                case .success(let saved):
                    if let saved {
                        self.frames += 1; self.segmentFrames += 1
                        self.lastTimestamp = now
                        self.lastPose = pose
                        self.visibleTags = saved.ids
                        self.seenTags.formUnion(saved.ids)
                        let camPos = SIMD3<Float>(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
                        for id in saved.ids {
                            self.tagCounts[id, default: 0] += 1
                            self.tagPositions[id, default: []].append(camPos)
                        }
                        self.baselineReadyTags = self.tagPositions.values.filter { pts in
                            guard pts.count >= 3 else { return false }
                            var maxD: Float = 0
                            for i in 0..<pts.count {
                                for j in (i+1)..<pts.count {
                                    maxD = max(maxD, simd_distance(pts[i], pts[j]))
                                }
                            }
                            return maxD >= 0.12
                        }.count
                        if let preview = saved.coveragePreview { self.coveragePreview = preview }
                    } else {
                        self.blurredFrames += 1
                        self.guidance = "Low image detail / possible blur"
                    }
                case .failure(let error):
                    self.stopReason = "error: " + error.localizedDescription
                    if self.active { self.stop(reason: self.stopReason) }
                }
                if self.finishing { self.finalizeSession() }
            }
        }
    }

    private func updateTracking(_ value: String) {
        if tracking != value { tracking = value }
    }

    private func updateGuidance(_ value: String) {
        if guidance != value { guidance = value }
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
