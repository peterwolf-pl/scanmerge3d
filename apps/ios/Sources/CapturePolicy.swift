import Foundation

struct CapturePolicy {
    enum Mode: String, CaseIterable, Identifiable {
        case adaptive, timed
        var id: String { rawValue }
    }
    struct Decision {
        let capture: Bool
        let reason: String
    }
    var mode: Mode = .adaptive
    let minimumInterval = 0.25
    let maximumInterval = 1.5
    let minimumTranslation = 0.04
    let minimumRotation = 5.0
    let maximumSpeed = 0.65
    let maximumAngularSpeed = 60.0
    let minimumSharpness = 4.0

    func decide(elapsed: Double, translation: Double, rotation: Double,
                speed: Double, angularSpeed: Double, first: Bool) -> Decision {
        guard speed.isFinite, angularSpeed.isFinite, speed >= 0, angularSpeed >= 0 else {
            return Decision(capture: false, reason: "Waiting for stable motion estimate")
        }
        if mode == .timed {
            return Decision(capture: first || elapsed >= 0.5, reason: "Timed recording")
        }
        if speed > maximumSpeed || angularSpeed > maximumAngularSpeed {
            return Decision(capture: false, reason: "Move more slowly")
        }
        if first { return Decision(capture: true, reason: "First stable frame") }
        if elapsed < minimumInterval { return Decision(capture: false, reason: "Sampling interval") }
        let moved = translation >= minimumTranslation || rotation >= minimumRotation
        let due = elapsed >= maximumInterval
        return Decision(capture: moved || due, reason: moved || due ? "Keyframe" : "Change viewpoint")
    }

    func accepts(sharpness: Double, tagsDetected: Int = 0) -> Bool {
        let floor = tagsDetected > 0 ? 2.5 : minimumSharpness
        return sharpness.isFinite && (mode == .timed || sharpness >= floor)
    }
}

/// Variance of the 4-neighbour Laplacian on a sparse fixed-offset luma grid.
/// Score is a heuristic, not a calibrated measure of optical resolution.
func lumaSharpness(_ pixels: UnsafePointer<UInt8>, width: Int, height: Int, stride: Int) -> Double {
    guard width >= 8, height >= 8, stride >= width else { return 0 }
    let step = max(2, min(width, height) / 160)
    var sum = 0.0, sum2 = 0.0, count = 0.0
    for y in Swift.stride(from: 2, to: height-2, by: step) {
        for x in Swift.stride(from: 2, to: width-2, by: step) {
            let i = y * stride + x
            let v = Double(Int(pixels[i-1]) + Int(pixels[i+1]) + Int(pixels[i-stride]) + Int(pixels[i+stride]) - 4*Int(pixels[i]))
            sum += v; sum2 += v*v; count += 1
        }
    }
    return count > 0 ? max(0, sum2/count - pow(sum/count, 2)) : 0
}
