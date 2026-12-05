import ARKit
import Combine
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import UIKit
import simd

/// State and ARSession delegate callbacks are confined to the main queue.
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
    @Published private(set) var coveredCells = 0
    @Published private(set) var coverageCapped = false
    @Published private(set) var observedFloorCells: Set<FloorCell> = []
    @Published private(set) var tagCounts: [Int: Int] = [:]
    @Published private(set) var baselineReadyTags = 0
    private var tagPositions: [Int: [SIMD3<Float>]] = [:]
    private var normalTrackingFrames = 0
    private var policy = CapturePolicy()
    private var lastPose: simd_float4x4?
    private var motionPose: simd_float4x4?
    private var motionTimestamp: Double?
    private var lastAttempt = -Double.infinity
    private var surfaceCells: Set<SurfaceCell> = []
    private var floorCells: Set<FloorCell> = []
    private let cellLimit = 50000
    private let minimumFreeBytes: Int64 = 512 * 1024 * 1024

    override init() {
        super.init()
        session.delegate = self
        session.delegateQueue = .main
    }

    func start(label: String) {
        guard supported, !active, !finishing else { return }
        do {
            let docs = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                   appropriateFor: nil, create: true)
            let id = UUID().uuidString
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
            coveredCells = 0
            coverageCapped = false
            surfaceCells = []
            floorCells = []
            observedFloorCells = []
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
            session.run(config, options: [.resetTracking, .removeExistingAnchors])
        } catch { status = "Start failed: " + error.localizedDescription }
    }

    func stop(reason: String) {
        guard active else { return }
        active = false
        finishing = true
        stopReason = reason
        session.pause()
        if !busy { finalizeSession() }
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
        } catch { status = "Manifest finalization failed; committed frames remain recoverable." }
        manifest = nil
        self.root = nil
        finishing = false
        tracking = "Idle"
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard active, let root else { return }
        switch frame.camera.trackingState {
        case .normal:
            tracking = "Normal"
            normalTrackingFrames += 1
        case .limited(let reason):
            tracking = "Limited: \(reason)"
            normalTrackingFrames = 0
            motionPose = nil; motionTimestamp = nil
            return
        case .notAvailable:
            tracking = "Unavailable"
            normalTrackingFrames = 0
            motionPose = nil; motionTimestamp = nil
            return
        @unknown default:
            tracking = "Unknown"
            normalTrackingFrames = 0
            motionPose = nil; motionTimestamp = nil
            return
        }
        guard normalTrackingFrames >= 3 else {
            guidance = "Stabilizing ARKit tracking..."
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
        guard dt <= 1 else { guidance = "Waiting for stable motion"; return }
        let speed = Double(poseDistance(previous, pose)) / dt
        let angularSpeed = poseAngle(previous, pose) / dt
        let decision = policy.decide(elapsed: now-lastTimestamp,
            translation: lastPose.map { Double(poseDistance($0, pose)) } ?? 0,
            rotation: lastPose.map { poseAngle($0, pose) } ?? 0,
            speed: speed, angularSpeed: angularSpeed, first: lastPose == nil)
        guidance = decision.reason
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
                        for cell in saved.cells {
                            if self.surfaceCells.count >= self.cellLimit {
                                self.coverageCapped = true; break
                            }
                            if self.surfaceCells.insert(cell).inserted {
                                self.floorCells.insert(FloorCell(x: cell.x, z: cell.z))
                            }
                        }
                        self.coveredCells = self.surfaceCells.count
                        self.observedFloorCells = self.floorCells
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
        return CaptureResult(ids: Array(Set(tags.detections.map(\.id))).sorted(),
                             cells: observedSurfaceCells(frame))
    }

    private static func writeRaster(_ pixel: CVPixelBuffer, expected: OSType,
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

    private static func writeJSON<T: Encodable>(_ value: T, to url: URL) throws {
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
private struct Raster: Codable {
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
    let cells: Set<SurfaceCell>
}
