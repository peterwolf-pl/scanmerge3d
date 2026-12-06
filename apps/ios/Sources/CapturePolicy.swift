import Foundation

struct CapturePolicy {
    enum Mode: String, Codable, CaseIterable, Identifiable {
        case adaptive, timed
        var id: String { rawValue }
    }
    struct Decision {
        let capture: Bool
        let reason: String
    }
    var mode: Mode = .adaptive
    var minimumInterval = 0.25
    var maximumInterval = 1.5
    var minimumTranslation = 0.04
    var minimumRotation = 5.0
    var maximumSpeed = 0.65
    var maximumAngularSpeed = 60.0
    var minimumSharpness = 4.0
    var motionBlurRejection = true

    init() {}

    init(settings: CaptureSettings, thermalSlowdownFactor: Double = 1.0) {
        let factor = max(1.0, thermalSlowdownFactor)
        mode = settings.samplingMode
        let intervalFromProfile = settings.camera.minimumFrameIntervalMs / 1000.0
        let intervalFromRateCap = 1.0 / max(1.0, settings.camera.maximumCaptureFrameRateHz)
        minimumInterval = max(intervalFromProfile, intervalFromRateCap) * factor
        maximumInterval = settings.camera.stationaryFrameIntervalSec * factor
        minimumTranslation = settings.camera.translationThresholdMm / 1000.0
        minimumRotation = settings.camera.rotationThresholdDeg
        maximumSpeed = settings.camera.maximumSpeedMps
        maximumAngularSpeed = settings.camera.maximumAngularSpeedDegPerSec
        minimumSharpness = settings.camera.minimumImageSharpness
        motionBlurRejection = settings.camera.motionBlurRejection
    }

    func decide(elapsed: Double, translation: Double, rotation: Double,
                speed: Double, angularSpeed: Double, first: Bool) -> Decision {
        guard speed.isFinite, angularSpeed.isFinite, speed >= 0, angularSpeed >= 0 else {
            return Decision(capture: false, reason: "Waiting for stable motion estimate")
        }
        if mode == .timed {
            return Decision(capture: first || elapsed >= max(0.5, minimumInterval), reason: "Timed recording")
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
        let floor = tagsDetected > 0 ? min(2.5, minimumSharpness) : minimumSharpness
        return sharpness.isFinite && (mode == .timed || !motionBlurRejection || sharpness >= floor)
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
