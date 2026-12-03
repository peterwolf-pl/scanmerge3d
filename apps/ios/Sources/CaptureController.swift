import ARKit
import Combine
import CoreImage
import CoreVideo
import Foundation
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
    private let interval = 0.5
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
        if !busy { finalize() }
    }

    private func finalize() {
        guard let root, var info = manifest else {
            finishing = false
            return
        }
        info.state = stopReason.hasPrefix("error:") ? "partial" : "complete"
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
        case .normal: tracking = "Normal"
        case .limited(let reason):
            tracking = "Limited: \(reason)"
            return
        case .notAvailable:
            tracking = "Unavailable"
            return
        @unknown default:
            tracking = "Unknown"
            return
        }
        guard !busy, frame.timestamp - lastTimestamp >= interval else { return }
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
        lastTimestamp = frame.timestamp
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
            let result: Result<[Int], Error> = Result {
                try FileManager.default.createDirectory(at: segment, withIntermediateDirectories: true)
                return try self.persist(frame: frame, root: segment, index: index)
            }
            DispatchQueue.main.async {
                self.busy = false
                switch result {
                case .success(let ids):
                    self.frames += 1; self.segmentFrames += 1
                    self.visibleTags = ids
                    self.seenTags.formUnion(ids)
                case .failure(let error):
                    self.stopReason = "error: " + error.localizedDescription
                    if self.active { self.stop(reason: self.stopReason) }
                }
                if self.finishing { self.finalize() }
            }
        }
    }

    func sessionWasInterrupted(_ session: ARSession) { stop(reason: "AR interruption") }
    func session(_ session: ARSession, didFailWithError error: Error) {
        stop(reason: "error: " + error.localizedDescription)
    }

    private func persist(frame: ARFrame, root: URL, index: Int) throws -> [Int] {
        let name = String(format: "frame_%08d", index)
        let staging = root.appendingPathComponent("." + name + ".tmp", isDirectory: true)
        let target = root.appendingPathComponent(name, isDirectory: true)
        let fm = FileManager.default
        try fm.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: staging) }
        let rgb = frame.capturedImage
        let tags = try detector.detect(rgb)
        try Self.writeJSON(tags, to: staging.appendingPathComponent("apriltags.json"))
        let image = CIImage(cvPixelBuffer: rgb)
        guard let color = CGColorSpace(name: CGColorSpace.sRGB),
              let jpeg = context.jpegRepresentation(of: image, colorSpace: color,
                  options: [CIImageRepresentationOption.lossyCompressionQuality: 0.98]) else {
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
            depth: depthInfo, confidence: confidenceInfo, tracking: "normal")
        try Self.writeJSON(meta, to: staging.appendingPathComponent("frame.json"))
        // Same-volume directory rename is the frame commit boundary.
        try fm.moveItem(at: staging, to: target)
        return Array(Set(tags.detections.map(\.id))).sorted()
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
}
