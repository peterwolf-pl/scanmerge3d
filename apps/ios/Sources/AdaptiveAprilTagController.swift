import Foundation

/// Adaptive AprilTag 36h11 detection profile controller with hysteresis/anti-thrashing.
/// Preserves marker family (`tag36h11`) and native corner order (`apriltag_native_p0_p1_p2_p3`).
struct AdaptiveAprilTagController: Equatable {
    enum ThermalLevel: Int, Comparable, Codable, Equatable {
        case nominal = 0
        case fair = 1
        case serious = 2
        case critical = 3

        static func < (lhs: ThermalLevel, rhs: ThermalLevel) -> Bool {
            lhs.rawValue < rhs.rawValue
        }

        init(processThermalState: ProcessInfo.ThermalState) {
            switch processThermalState {
            case .nominal: self = .nominal
            case .fair: self = .fair
            case .serious: self = .serious
            case .critical: self = .critical
            @unknown default: self = .fair
            }
        }
    }

    struct Observation {
        let timestampSec: Double
        let minMarkerPixelSize: Double?
        let minDecisionMargin: Double?
        let cameraSpeedMps: Double
        let angularSpeedDegPerSec: Double
        let processingTimeMs: Double
        let estimatedDistanceM: Double?
        let thermalLevel: ThermalLevel
    }

    private(set) var activeProfile: AprilTagDetectionSettings.DetectionQuality
    private let baseProfile: AprilTagDetectionSettings.DetectionQuality
    private let minimumDecisionMargin: Double
    private let enabled: Bool
    private let dwellFramesRequired: Int
    private let minSwitchIntervalSec: Double
    private let processingBudgetMs: Double

    private var candidateProfile: AprilTagDetectionSettings.DetectionQuality?
    private var candidateStreak: Int = 0
    private var lastSwitchTimestamp: Double = -.infinity

    init(baseProfile: AprilTagDetectionSettings.DetectionQuality = .standard,
         minimumDecisionMargin: Double = 20.0,
         enabled: Bool = true,
         dwellFramesRequired: Int = 3,
         minSwitchIntervalSec: Double = 2.0,
         processingBudgetMs: Double = 35.0) {
        self.baseProfile = baseProfile
        self.activeProfile = baseProfile
        self.minimumDecisionMargin = minimumDecisionMargin
        self.enabled = enabled
        self.dwellFramesRequired = max(1, dwellFramesRequired)
        self.minSwitchIntervalSec = max(0.0, minSwitchIntervalSec)
        self.processingBudgetMs = max(5.0, processingBudgetMs)
    }

    mutating func reset() {
        activeProfile = baseProfile
        candidateProfile = nil
        candidateStreak = 0
        lastSwitchTimestamp = -.infinity
    }

    /// Evaluates current frame telemetry and returns the active profile (plus whether it changed).
    @discardableResult
    mutating func update(_ obs: Observation) -> (profile: AprilTagDetectionSettings.DetectionQuality, changed: Bool) {
        guard enabled, obs.timestampSec.isFinite else {
            return (activeProfile, false)
        }

        // Immediate thermal safety downgrade prevents overheating and frame stalls.
        if obs.thermalLevel >= .critical {
            if activeProfile != .energySaving {
                activeProfile = .energySaving
                candidateProfile = nil
                candidateStreak = 0
                lastSwitchTimestamp = obs.timestampSec
                return (activeProfile, true)
            }
            return (activeProfile, false)
        }

        let target = recommendedProfile(for: obs)
        if target == activeProfile {
            candidateProfile = nil
            candidateStreak = 0
            return (activeProfile, false)
        }

        if candidateProfile == target {
            candidateStreak += 1
        } else {
            candidateProfile = target
            candidateStreak = 1
        }

        let elapsed = obs.timestampSec - lastSwitchTimestamp
        guard candidateStreak >= dwellFramesRequired, elapsed >= minSwitchIntervalSec else {
            return (activeProfile, false)
        }

        activeProfile = target
        candidateProfile = nil
        candidateStreak = 0
        lastSwitchTimestamp = obs.timestampSec
        return (activeProfile, true)
    }

    private func recommendedProfile(for obs: Observation) -> AprilTagDetectionSettings.DetectionQuality {
        // 1) Thermal and latency pressure cap maximum resolution.
        if obs.thermalLevel == .serious || obs.processingTimeMs > processingBudgetMs * 1.4 {
            return .energySaving
        }
        if obs.processingTimeMs > processingBudgetMs {
            return .standard
        }

        // 2) Fast camera motion favors faster detection over decimate 1.0/1.5.
        if obs.cameraSpeedMps > 0.45 || obs.angularSpeedDegPerSec > 35.0 {
            return .standard
        }

        // 3) Small, distant, or low-confidence markers while camera is steady benefit from higher accuracy.
        let smallPixels = (obs.minMarkerPixelSize ?? .infinity) < 32.0
        let tinyPixels = (obs.minMarkerPixelSize ?? .infinity) < 20.0
        let farDistance = (obs.estimatedDistanceM ?? 0.0) > 2.5
        let lowConfidence = (obs.minDecisionMargin ?? .infinity) < (minimumDecisionMargin + 10.0)
        let steadyCamera = obs.cameraSpeedMps <= 0.15 && obs.angularSpeedDegPerSec <= 15.0

        if steadyCamera && (tinyPixels || (smallPixels && farDistance && lowConfidence)) && obs.thermalLevel == .nominal {
            return baseProfile == .calibration ? .calibration : .highAccuracy
        }
        if smallPixels || farDistance || lowConfidence {
            return (baseProfile == .energySaving) ? .standard : (baseProfile == .calibration ? .calibration : .highAccuracy)
        }

        // 4) Large, high-confidence close markers can safely step to Standard/base profile.
        if let px = obs.minMarkerPixelSize, px > 95.0,
           let margin = obs.minDecisionMargin, margin >= minimumDecisionMargin + 25.0,
           obs.thermalLevel >= .fair {
            return .energySaving
        }
        return baseProfile
    }
}
