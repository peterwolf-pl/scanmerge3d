import Foundation
import simd

/// Operator-selected AR feature, not the center of a reconstructed mesh.
/// Only saved photos looking toward that feature may fill a viewpoint bin.
struct ObjectOrbit {
    enum Band: Int, CaseIterable { case low, level, high }
    private var samples: [Int: SIMD3<Double>] = [:] // 3 elevation bands × 8 azimuths
    func count(_ band: Band) -> Int { samples.keys.filter { $0 / 8 == band.rawValue }.count }
    var summary: String { "Low \(count(.low))/8 · Level \(count(.level))/8 · High \(count(.high))/8" }

    mutating func record(target: SIMD3<Double>, camera: SIMD3<Double>, forward: SIMD3<Double>) -> Bool {
        let ray = camera - target
        let radius = simd_length(ray), horizontal = hypot(ray.x, ray.z), length = simd_length(forward)
        guard radius.isFinite, radius >= 0.15, horizontal > 0.05, length.isFinite, length > 0,
              simd_dot(-ray / radius, forward / length) >= cos(25 * Double.pi / 180) else { return false }
        let elevation = atan2(ray.y, horizontal) * 180 / .pi
        let band: Band = elevation > 15 ? .high : elevation < -15 ? .low : .level
        let azimuth = atan2(ray.x, ray.z) + 2 * .pi
        let bin = band.rawValue * 8 + Int(floor(azimuth * 4 / .pi)) % 8
        guard samples[bin] == nil, !samples.values.contains(where: { simd_distance($0, camera) < 0.08 }) else { return false }
        samples[bin] = camera
        return true
    }
}
