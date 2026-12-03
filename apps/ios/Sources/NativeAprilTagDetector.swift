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
    let schema_version = 1
    let family = "tag36h11"
    let detector = "AprilTag 3.4.5"
    let corner_order = "apriltag_native_p0_p1_p2_p3"
    let image_width: Int
    let image_height: Int
    let detections: [NativeTag]
}

enum TagError: Error { case unavailable, pixelFormat, detectionFailed }

/// Confine all detection calls to the existing serial capture writer.
final class NativeAprilTagDetector {
    private let handle: UnsafeMutableRawPointer? = sm_tag_create()
    deinit { if let handle { sm_tag_destroy(handle) } }

    func detect(_ image: CVPixelBuffer) throws -> NativeTagFrame {
        guard let handle else { throw TagError.unavailable }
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
        let capacity = 587
        var records = [Double](repeating: 0, count: capacity * 13)
        let count = records.withUnsafeMutableBufferPointer { buffer in
            sm_tag_detect(handle, bytes.assumingMemoryBound(to: UInt8.self), Int32(w),
                          Int32(h), Int32(stride), buffer.baseAddress, Int32(capacity))
        }
        guard count >= 0 else { throw TagError.detectionFailed }
        let detections = (0..<Int(count)).map { i -> NativeTag in
            let o = i * 13
            return NativeTag(id: Int(records[o]), hamming: Int(records[o+1]),
                             decision_margin: records[o+2],
                             center_px: [records[o+3], records[o+4]],
                             corners_px: (0..<4).map { j in
                                 [records[o+5+2*j], records[o+6+2*j]]
                             })
        }
        return NativeTagFrame(image_width: w, image_height: h, detections: detections)
    }
}
