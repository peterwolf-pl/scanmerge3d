import ARKit
import Combine
import CoreImage
import Foundation
import ImageIO
import UIKit

/// One stationary object, one independent tracking frame and one flat Mac image set.
/// Main-queue state machine; exactly one requested frame / disk transaction in flight.
final class ObjectPhotoCapture: NSObject, ObservableObject, ARSessionDelegate {
    let session = ARSession()
    @Published private(set) var active = false
    @Published private(set) var busy = false
    @Published private(set) var normal = false
    @Published private(set) var saved = 0
    @Published private(set) var orbit = ObjectOrbit()
    @Published private(set) var target: SIMD3<Double>?
    @Published private(set) var status = "Keep the object stationary. Move the camera, not the object."
    @Published private(set) var highResolution = false
    @Published private(set) var offerVideoFallback = false
    @Published private(set) var savedURL: URL?
    var onTakeCompleted: ((URL) -> Void)?
    private var take: Take?
    private var root: URL?
    private let writer = DispatchQueue(label: "scanmerge.object.writer", qos: .utility)
    private let context = CIContext(options: [.cacheIntermediates: false])

    override init() {
        super.init()
        session.delegate = self
        session.delegateQueue = .main
    }

    private struct Take: Codable {
        let session_id, object_label, created_at, device_model, os_version: String
        var state = "recording", photo_count = 0
        var stop_reason: String?
        var guide_target_arkit_m: SIMD3<Double>?
    }
    private struct Photo: Encodable {
        let file, acquisition: String
        let timestamp_s: Double
        let rgb_width, rgb_height: Int
        let intrinsics, T_arkit_camera: [[Double]]
        let sharpness: Double?
        let depth, confidence: Raster?
    }

    func start(label: String) {
        let label = label.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !active, !busy, !label.isEmpty, ARWorldTrackingConfiguration.isSupported else { return }
        do {
            let id = UUID().uuidString.lowercased()
            let docs = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            let root = docs.appendingPathComponent("ObjectSets").appendingPathComponent(id)
            try FileManager.default.createDirectory(at: root.appendingPathComponent("photos/" + id), withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: root.appendingPathComponent("metadata"), withIntermediateDirectories: false)
            let take = Take(session_id: id, object_label: label, created_at: ISO8601DateFormatter().string(from: Date()), device_model: UIDevice.current.model, os_version: UIDevice.current.systemVersion)
            try CaptureController.writeJSON(take, to: root.appendingPathComponent("take.json"))
            self.root = root; self.take = take; savedURL = nil
            saved = 0; target = nil; orbit = ObjectOrbit(); normal = false; offerVideoFallback = false
            let config = ARWorldTrackingConfiguration()
            config.worldAlignment = .gravity
            if let format = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
                config.videoFormat = format; highResolution = true
            } else { highResolution = false }
            if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) { config.frameSemantics.insert(.sceneDepth) }
            active = true
            status = "Aim at a textured point near the middle of the object; lock it for the optional orbit guide."
            session.run(config, options: [.resetTracking, .removeExistingAnchors])
        } catch { status = "Could not start: \(error.localizedDescription)" }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard active else { return }
        let ready: Bool
        if case .normal = frame.camera.trackingState { ready = true } else { ready = false }
        if normal != ready { normal = ready }
    }

    func lockTarget() {
        guard active, !busy, (target == nil || saved == 0), let root, var take, let frame = session.currentFrame, case .normal = frame.camera.trackingState else { return }
        let t = frame.camera.transform
        let origin = xyz(t.columns.3), forward = -xyz(t.columns.2)
        var best = cos(3 * Double.pi / 180), candidate: SIMD3<Double>?
        for p in frame.rawFeaturePoints?.points ?? [] {
            let ray = SIMD3<Double>(p) - origin, distance = simd_length(ray)
            guard distance >= 0.15, distance <= 5 else { continue }
            let alignment = simd_dot(ray / distance, forward)
            if alignment > best { best = alignment; candidate = SIMD3<Double>(p) }
        }
        guard let candidate else { status = "No tracked feature near center. Aim at texture or continue without the guide."; return }
        take.guide_target_arkit_m = candidate
        do { try CaptureController.writeJSON(take, to: root.appendingPathComponent("take.json")) }
        catch { status = "Could not save guide point: \(error.localizedDescription)"; return }
        self.take = take; target = candidate
        status = "Amber point = guide reference only. Keep the object in view; overlap photos at several heights."
    }

    func shutter() {
        guard active, !busy, let root, let take, let frame = session.currentFrame, case .normal = frame.camera.trackingState else { return }
        if ProcessInfo.processInfo.thermalState == .critical { stop("thermal limit"); return }
        if let bytes = try? root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage, bytes < 512 * 1024 * 1024 { stop("low storage"); return }
        busy = true
        if highResolution {
            session.captureHighResolutionFrame { [weak self] frame, error in
                DispatchQueue.main.async { self?.receive(frame, error: error, root: root, id: take.session_id) }
            }
        } else { receive(frame, error: nil, root: root, id: take.session_id) }
    }

    func useVideoFrames() {
        guard active, !busy, offerVideoFallback else { return }
        highResolution = false; offerVideoFallback = false
        status = "Shutter will now save video-frame photos at their measured resolution."
    }

    private func receive(_ frame: ARFrame?, error: Error?, root: URL, id: String) {
        guard let frame, case .normal = frame.camera.trackingState, error == nil else {
            busy = false; offerVideoFallback = highResolution && error != nil
            status = error?.localizedDescription ?? "Tracking changed; no photo saved."
            if !active { finishTake() }; return
        }
        offerVideoFallback = false
        let index = saved, source = highResolution ? "arkit_high_resolution_frame" : "arkit_video_frame"
        let t = frame.camera.transform, camera = xyz(t.columns.3), forward = -xyz(t.columns.2)
        writer.async {
            let result = Result { try self.persist(frame, index: index, root: root, id: id, source: source) }
            DispatchQueue.main.async {
                self.busy = false
                switch result {
                case .success(let sharpness):
                    self.saved += 1
                    if sharpness == nil { self.status = "Photo saved; detail score unavailable for this pixel format." }
                    else if let sharpness, sharpness < CapturePolicy().minimumSharpness { self.status = "Photo saved; low detail / possible blur. Hold still and check diffuse light." }
                    else if let target = self.target {
                        self.status = self.orbit.record(target: target, camera: camera, forward: forward) ? "New viewpoint saved." : "Photo saved. Try another angle or height while aiming at the object."
                    } else { self.status = "Photo saved without orbit evidence." }
                case .failure(let error):
                    self.take?.stop_reason = "write error: \(error.localizedDescription)"
                    if self.active { self.active = false; self.session.pause() }
                }
                if !self.active { self.finishTake() }
            }
        }
    }

    private func persist(_ frame: ARFrame, index: Int, root: URL, id: String, source: String) throws -> Double? {
        let name = String(format: "photo_%08d", index), rgb = frame.capturedImage
        let folder = root.appendingPathComponent("metadata/" + name)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        let format = CVPixelBufferGetPixelFormatType(rgb)
        let hasByteLuma = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        let sharpness = hasByteLuma ? try? imageSharpness(rgb) : nil
        // Keep ARKit's own EXIF alongside the image, independent of encoder metadata support.
        try PropertyListSerialization.data(fromPropertyList: frame.exifData, format: .binary, options: 0)
            .write(to: folder.appendingPathComponent("exif.plist"), options: .atomic)
        let image = CIImage(cvPixelBuffer: rgb).settingProperties([kCGImagePropertyExifDictionary as String: frame.exifData])
        let t = frame.camera.transform, k = frame.camera.intrinsics
        let size = frame.camera.imageResolution
        guard Int(size.width) == CVPixelBufferGetWidth(rgb), Int(size.height) == CVPixelBufferGetHeight(rgb) else { throw PhotoError.calibrationSizeMismatch }
        var depth: Raster?, confidence: Raster?
        if let d = frame.sceneDepth {
            depth = try CaptureController.writeRaster(d.depthMap, expected: kCVPixelFormatType_DepthFloat32, bytesPerPixel: 4, name: "depth.f32le", folder: folder)
            if let c = d.confidenceMap { confidence = try CaptureController.writeRaster(c, expected: kCVPixelFormatType_OneComponent8, bytesPerPixel: 1, name: "confidence.u8", folder: folder) }
        }
        let file = "photos/\(id)/\(name).jpg"
        let photo = Photo(file: file, acquisition: source, timestamp_s: frame.timestamp, rgb_width: Int(size.width), rgb_height: Int(size.height), intrinsics: (0..<3).map { r in (0..<3).map { c in Double(k[c][r]) } }, T_arkit_camera: (0..<4).map { r in (0..<4).map { c in Double(t[c][r]) } }, sharpness: sharpness, depth: depth, confidence: confidence)
        try CaptureController.writeJSON(photo, to: folder.appendingPathComponent("photo.json"))
        guard let color = CGColorSpace(name: CGColorSpace.sRGB), let jpeg = context.jpegRepresentation(of: image, colorSpace: color, options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.98]) else { throw PhotoError.encoding }
        // Final atomic JPEG is the commit marker. Orphan metadata after a crash is not a photo.
        try jpeg.write(to: root.appendingPathComponent(file), options: .atomic)
        return sharpness
    }

    func stop(_ reason: String) {
        guard active else { return }
        active = false; normal = false; session.pause(); take?.stop_reason = reason
        if !busy { finishTake() }
    }
    func sessionWasInterrupted(_ session: ARSession) { stop("AR interruption") }
    func session(_ session: ARSession, didFailWithError error: Error) { stop("AR error: \(error.localizedDescription)") }

    private func finishTake() {
        guard var take, let root else { return }
        take.photo_count = saved
        take.state = saved > 0 && take.stop_reason == "operator" ? "finished" : "partial"
        do {
            try CaptureController.writeJSON(take, to: root.appendingPathComponent("take.json"))
            savedURL = root
            status = "\(take.state.capitalized): \(saved) photos · ObjectSets/\(take.session_id.prefix(8))… (\(take.stop_reason ?? "stopped"))"
            if saved > 0 {
                onTakeCompleted?(root)
            }
        } catch { status = "Could not finalize. Keep the entire ObjectSets folder; committed photos remain on disk." }
        self.take = nil; self.root = nil
    }
}

private func xyz(_ v: SIMD4<Float>) -> SIMD3<Double> { SIMD3(Double(v.x), Double(v.y), Double(v.z)) }
private enum PhotoError: Error { case calibrationSizeMismatch, encoding }
