import CoreVideo
import Foundation

struct NativeTag: Codable {
    let id: Int
    let hamming: Int
    let decision_margin: Double
    let center_px: [Double]
    let corners_px: [[Double]]
}

struct NativeTagFrame: Codable {
    var schema_version = 1
    var family = "tag36h11"
    var detector = "AprilTag 3.4.5"
    var corner_order = "apriltag_native_p0_p1_p2_p3"
    let image_width: Int
    let image_height: Int
    let detections: [NativeTag]
}

enum TagError: Error { case unavailable, pixelFormat, detectionFailed }

/// Confine all detection and configuration calls to the existing serial capture writer.
final class NativeAprilTagDetector {
    private let handle: UnsafeMutableRawPointer? = sm_tag_create()
    private static let capacity = 587
    private var records = [Double](repeating: 0, count: capacity * 13)
    private var minimumDecisionMargin: Double = 0.0
    private var maximumHammingDistance: Int = 1
    private(set) var lastDetectionDurationMs: Double = 0.0
    deinit { if let handle { sm_tag_destroy(handle) } }

    func configure(_ settings: AprilTagDetectionSettings) {
        minimumDecisionMargin = settings.minimumDecisionMargin
        maximumHammingDistance = settings.maximumHammingDistance
        setDetectionProfile(settings.detectionQuality)
    }

    func setDetectionProfile(_ profile: AprilTagDetectionSettings.DetectionQuality) {
        guard let handle else { return }
        _ = sm_tag_configure(
            handle,
            profile.quadDecimate,
            Int32(maximumHammingDistance)
        )
    }

    private func copyLuma(_ image: CVPixelBuffer, into handle: UnsafeMutableRawPointer) throws -> (Int, Int) {
        guard CVPixelBufferIsPlanar(image), CVPixelBufferGetPlaneCount(image) >= 1,
              [kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
               kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange].contains(CVPixelBufferGetPixelFormatType(image)),
              CVPixelBufferLockBaseAddress(image, .readOnly) == kCVReturnSuccess else {
            throw TagError.pixelFormat
        }
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard let bytes = CVPixelBufferGetBaseAddressOfPlane(image, 0) else {
            throw TagError.pixelFormat
        }
        let w = CVPixelBufferGetWidthOfPlane(image, 0)
        let h = CVPixelBufferGetHeightOfPlane(image, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        guard let width = Int32(exactly: w), let height = Int32(exactly: h),
              let rowBytes = Int32(exactly: stride),
              sm_tag_copy_luma(handle, bytes.assumingMemoryBound(to: UInt8.self),
                               width, height, rowBytes) >= 0 else { throw TagError.pixelFormat }
        return (w, h)
    }

    func detect(_ image: CVPixelBuffer) throws -> NativeTagFrame {
        guard let handle else { throw TagError.unavailable }
        let t0 = DispatchTime.now().uptimeNanoseconds
        let (w, h) = try copyLuma(image, into: handle) // unlock before native detection
        let count = records.withUnsafeMutableBufferPointer { buffer in
            sm_tag_detect(handle, buffer.baseAddress, Int32(Self.capacity))
        }
        lastDetectionDurationMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
        guard count >= 0 else { throw TagError.detectionFailed }
        let detections = (0..<Int(count)).compactMap { i -> NativeTag? in
            let o = i * 13
            let hamming = Int(records[o + 1])
            let margin = records[o + 2]
            guard hamming <= maximumHammingDistance, margin >= minimumDecisionMargin else { return nil }
            return NativeTag(id: Int(records[o]), hamming: hamming,
                             decision_margin: margin,
                             center_px: [records[o+3], records[o+4]],
                             corners_px: (0..<4).map { j in
                                 [records[o+5+2*j], records[o+6+2*j]]
                             })
        }
        return NativeTagFrame(image_width: w, image_height: h, detections: detections)
    }
}
