import Foundation
import simd

/// Bounded incremental per-marker observation, quality scoring, and baseline readiness tracker.
/// Preserves the capture readiness rule: >= `minObservations` saved observations
/// with pairwise camera-center baseline >= `minBaselineM`.
struct TagReadinessTracker: Equatable {
    enum MarkerStatus: String, Codable, Equatable {
        case notDetected = "Not detected"
        case detected = "Detected"
        case insufficientObservations = "Insufficient observations"
        case weakGeometry = "Weak geometry"
        case readyForRegistration = "Ready for registration"
        case rejected = "Rejected"
        case validated = "Validated"
    }

    struct MarkerObservation {
        let id: Int
        let decisionMargin: Double
        let hamming: Int
        let pixelSpan: Double
        let viewDirection: SIMD3<Float>?
    }

    struct MarkerState: Equatable {
        var count: Int = 0
        var maxDistance: Float = 0
        var isReady: Bool = false
        var status: MarkerStatus = .notDetected
        var qualityScore: Double = 0
        var marginSum: Double = 0
        var minMargin: Double = .infinity
        var hammingSum: Int = 0
        var maxHamming: Int = 0
        var minPixelSpan: Double = .infinity
        var maxPixelSpan: Double = 0
        var minRayDot: Float = 1.0
        var firstRayDir: SIMD3<Float>?
        // Retained only until the marker reaches readiness, bounded by `maxSamplesPerMarker`.
        var samples: [SIMD3<Float>] = []

        var meanMargin: Double { count > 0 ? marginSum / Double(count) : 0 }
        var viewpointSpreadDeg: Double {
            let clamped = Double(max(-1.0, min(1.0, minRayDot)))
            return acos(clamped) * 180.0 / .pi
        }
    }

    let minObservations: Int
    let minBaselineM: Float
    let maxSamplesPerMarker: Int
    let maxMarkers: Int

    private(set) var states: [Int: MarkerState] = [:]
    private(set) var counts: [Int: Int] = [:]
    private(set) var statuses: [Int: MarkerStatus] = [:]
    private(set) var readyCount: Int = 0

    init(minObservations: Int = 3,
         minBaselineM: Float = 0.12,
         maxSamplesPerMarker: Int = 64,
         maxMarkers: Int = 587) {
        self.minObservations = max(1, minObservations)
        self.minBaselineM = max(0, minBaselineM)
        self.maxSamplesPerMarker = max(4, maxSamplesPerMarker)
        self.maxMarkers = max(1, maxMarkers)
    }

    mutating func reset() {
        states.removeAll(keepingCapacity: false)
        counts.removeAll(keepingCapacity: false)
        statuses.removeAll(keepingCapacity: false)
        readyCount = 0
    }

    mutating func record(tagIDs: [Int], cameraPosition: SIMD3<Float>) {
        let obs = tagIDs.map {
            MarkerObservation(id: $0, decisionMargin: 40.0, hamming: 0, pixelSpan: 48.0, viewDirection: nil)
        }
        record(observations: obs, cameraPosition: cameraPosition)
    }

    mutating func record(observations: [MarkerObservation], cameraPosition: SIMD3<Float>) {
        guard cameraPosition.x.isFinite, cameraPosition.y.isFinite, cameraPosition.z.isFinite else { return }
        var seenInFrame = Set<Int>()
        for obs in observations where seenInFrame.insert(obs.id).inserted {
            recordSingle(obs, cameraPosition: cameraPosition)
        }
    }

    private mutating func recordSingle(_ obs: MarkerObservation, cameraPosition: SIMD3<Float>) {
        let id = obs.id
        if states[id] == nil && states.count >= maxMarkers {
            return
        }
        var state = states[id] ?? MarkerState()
        state.count += 1
        counts[id] = state.count

        if obs.decisionMargin.isFinite {
            state.marginSum += obs.decisionMargin
            state.minMargin = min(state.minMargin, obs.decisionMargin)
        }
        state.hammingSum += max(0, obs.hamming)
        state.maxHamming = max(state.maxHamming, max(0, obs.hamming))
        if obs.pixelSpan.isFinite && obs.pixelSpan > 0 {
            state.minPixelSpan = min(state.minPixelSpan, obs.pixelSpan)
            state.maxPixelSpan = max(state.maxPixelSpan, obs.pixelSpan)
        }
        if let dir = obs.viewDirection, simd_length_squared(dir) > 1e-6 {
            let unit = simd_normalize(dir)
            if let first = state.firstRayDir {
                state.minRayDot = min(state.minRayDot, simd_dot(first, unit))
            } else {
                state.firstRayDir = unit
            }
        }

        if !state.isReady {
            for existing in state.samples {
                let d = simd_distance(existing, cameraPosition)
                if d > state.maxDistance {
                    state.maxDistance = d
                }
            }
            if state.count >= minObservations && state.maxDistance >= minBaselineM {
                state.isReady = true
                state.samples.removeAll(keepingCapacity: false)
                readyCount += 1
            } else if state.samples.count < maxSamplesPerMarker {
                state.samples.append(cameraPosition)
            } else {
                Self.retainExtremal(sample: cameraPosition, in: &state.samples)
            }
        }

        if state.isReady {
            state.status = .readyForRegistration
        } else if state.count == 1 {
            state.status = .detected
        } else if state.count < minObservations {
            state.status = .insufficientObservations
        } else {
            state.status = .weakGeometry
        }

        let obsScore = min(1.0, Double(state.count) / Double(max(1, minObservations * 2))) * 25.0
        let baselineScore = min(1.0, Double(state.maxDistance) / Double(max(0.05, minBaselineM * 2.0))) * 35.0
        let marginScore = min(1.0, max(0.0, state.meanMargin / 60.0)) * 25.0
        let hammingPenalty = Double(state.maxHamming) * 5.0
        let spreadScore = state.firstRayDir != nil ? min(1.0, state.viewpointSpreadDeg / 25.0) * 15.0 : 10.0
        state.qualityScore = max(0.0, min(100.0, obsScore + baselineScore + marginScore + spreadScore - hammingPenalty))

        statuses[id] = state.status
        states[id] = state
    }

    private static func retainExtremal(sample: SIMD3<Float>, in samples: inout [SIMD3<Float>]) {
        guard !samples.isEmpty else { return }
        var centroid = SIMD3<Float>.zero
        for p in samples { centroid += p }
        centroid /= Float(samples.count)
        var minIdx = 0
        var minDistSq = simd_distance_squared(samples[0], centroid)
        for i in 1..<samples.count {
            let dSq = simd_distance_squared(samples[i], centroid)
            if dSq < minDistSq {
                minDistSq = dSq
                minIdx = i
            }
        }
        if simd_distance_squared(sample, centroid) > minDistSq {
            samples[minIdx] = sample
        }
    }
}
