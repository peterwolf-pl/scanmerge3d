import Foundation
import simd

/// Bounded incremental per-marker observation & baseline readiness tracker.
/// Preserves the capture readiness rule: >= `minObservations` saved observations
/// with pairwise camera-center baseline >= `minBaselineM`.
struct TagReadinessTracker: Equatable {
    struct MarkerState: Equatable {
        var count: Int = 0
        var maxDistance: Float = 0
        var isReady: Bool = false
        // Retained only until the marker reaches readiness, bounded by `maxSamplesPerMarker`.
        var samples: [SIMD3<Float>] = []
    }

    let minObservations: Int
    let minBaselineM: Float
    let maxSamplesPerMarker: Int
    let maxMarkers: Int

    private(set) var states: [Int: MarkerState] = [:]
    private(set) var counts: [Int: Int] = [:]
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
        readyCount = 0
    }

    mutating func record(tagIDs: [Int], cameraPosition: SIMD3<Float>) {
        guard cameraPosition.x.isFinite, cameraPosition.y.isFinite, cameraPosition.z.isFinite else { return }
        var seenInFrame = Set<Int>()
        for id in tagIDs where seenInFrame.insert(id).inserted {
            recordSingle(id: id, cameraPosition: cameraPosition)
        }
    }

    private mutating func recordSingle(id: Int, cameraPosition: SIMD3<Float>) {
        if states[id] == nil && states.count >= maxMarkers {
            return
        }
        var state = states[id] ?? MarkerState()
        state.count += 1
        counts[id] = state.count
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
