import Foundation
import simd

struct SurfaceCell: Hashable {
    let x, y, z: Int

    init(sample: SIMD3<Float>) {
        x = Int(floor(Double(sample.x) / 0.10))
        y = Int(floor(Double(sample.y) / 0.10))
        z = Int(floor(Double(sample.z) / 0.10))
    }

    init(x: Int, y: Int, z: Int) {
        self.x = x; self.y = y; self.z = z
    }
}

enum SurfaceRegionColor: UInt8, Codable, Equatable {
    case green = 0   // Sufficiently observed
    case yellow = 1  // Weak or incomplete observations
    case red = 2     // Expected but missing geometry
    case blue = 3    // Current capture region
    case gray = 4    // Unknown or unclassified region
}

struct SurfaceRegionMetrics: Equatable {
    var observationCount: Int = 0
    var minConfidence: UInt8 = 2
    var confidenceSum: Double = 0
    var distanceSumM: Double = 0
    var minDistanceM: Float = .infinity
    var maxDistanceM: Float = 0
    var sharpnessSum: Double = 0
    var sharpnessSamples: Int = 0
    var photographicCoverageCount: Int = 0
    var minRayCosine: Double = 1.0
    var maxBaselineM: Float = 0
    var geometricUncertaintyM: Double = 0.25

    var meanConfidence: Double { observationCount > 0 ? confidenceSum / Double(observationCount) : 0.0 }
    var meanDistanceM: Double { observationCount > 0 ? distanceSumM / Double(observationCount) : 0.0 }
    var meanSharpness: Double { sharpnessSamples > 0 ? sharpnessSum / Double(sharpnessSamples) : 0.0 }
    var viewingAngleDiversityDeg: Double {
        let clamped = max(-1.0, min(1.0, minRayCosine))
        return acos(clamped) * 180.0 / .pi
    }

    mutating func observe(
        camera: SIMD3<Float>,
        anchor: SIMD3<Float>,
        firstCamera: SIMD3<Float>?,
        confidence: UInt8,
        cameraDistanceM: Float,
        sharpness: Double?,
        photographicFrame: Bool,
        focalPx: Double = 1000.0
    ) {
        observationCount += 1
        minConfidence = min(minConfidence, confidence)
        confidenceSum += Double(confidence)
        if cameraDistanceM.isFinite && cameraDistanceM > 0 {
            distanceSumM += Double(cameraDistanceM)
            minDistanceM = min(minDistanceM, cameraDistanceM)
            maxDistanceM = max(maxDistanceM, cameraDistanceM)
        }
        if let sharpness, sharpness.isFinite && sharpness >= 0 {
            sharpnessSum += sharpness
            sharpnessSamples += 1
        }
        if photographicFrame {
            photographicCoverageCount += 1
        }
        if let firstCamera {
            let baseline = simd_distance(camera, firstCamera)
            if baseline.isFinite {
                maxBaselineM = max(maxBaselineM, baseline)
            }
            let r1 = SIMD3<Double>(firstCamera - anchor)
            let r2 = SIMD3<Double>(camera - anchor)
            let n1 = simd_length(r1), n2 = simd_length(r2)
            if n1 > 1e-4 && n2 > 1e-4 {
                minRayCosine = min(minRayCosine, simd_dot(r1, r2) / (n1 * n2))
            }
        }
        // Analytical range/baseline geometric uncertainty indicator (meters), scaled by confidence.
        let r = max(0.2, meanDistanceM)
        let confScale = max(1.0, 3.0 - meanConfidence)
        let effBaseline = max(0.04, Double(maxBaselineM))
        geometricUncertaintyM = min(0.50, confScale * (1.0 / max(100.0, focalPx)) * (r * r) / effBaseline)
    }
}

struct SurfaceSampleDetail {
    let cell: SurfaceCell
    let point: SIMD3<Float>
    let confidence: UInt8
    let cameraDistanceM: Float
}

struct SpatialCoverageStats: Equatable {
    var observedCount: Int = 0
    var greenCount: Int = 0
    var yellowCount: Int = 0
    var blueCount: Int = 0
    var grayCount: Int = 0
    var meanConfidence: Double = 0
    var meanViewingAngleDiversityDeg: Double = 0
    var meanCameraDistanceM: Double = 0
    var meanSharpness: Double = 0
    var photographicRegionCount: Int = 0
    var meanGeometricUncertaintyM: Double = 0
    var multiViewOverlapRatio: Double = 0
}

/// Live spatial coverage guidance for observed and expected surface regions.
struct CoverageProgress {
    struct Preview: Equatable {
        let id = UUID()
        var amber: [SIMD3<Float>] = []
        var green: [SIMD3<Float>] = []
        var blue: [SIMD3<Float>] = []
        var gray: [SIMD3<Float>] = []
        var capped = false
        var stats = SpatialCoverageStats()
    }

    private struct Observation {
        let point: SIMD3<Float>
        var firstCamera: SIMD3<Float>? // Kept while promoting to green; nil once sufficiently observed
        var metrics = SurfaceRegionMetrics()
        var isGreen = false
    }

    private var cells: [SurfaceCell: Observation] = [:]
    private var activeFrameCells: Set<SurfaceCell> = []
    private var lastFrameIndex = -1
    private var capped = false
    private let cellLimit: Int
    private static let maximumSampleDistance = 0.06 // meters from the first observed point
    private static let minimumBaseline = 0.12 // meters between camera centers
    private static let maximumRayCosine = cos(12 * Double.pi / 180)
    private static let minimumPromotableConfidence = 1.0

    init(cellLimit: Int = 50_000) {
        self.cellLimit = cellLimit
    }

    mutating func reset() {
        self = CoverageProgress(cellLimit: cellLimit)
    }

    var summaryStats: SpatialCoverageStats {
        computeStats(blueCount: activeFrameCells.count, grayCount: 0)
    }

    /// Returns incomplete (yellow) cells for geometry-driven Next Best View prioritization.
    func incompleteCells(limit: Int = 64) -> [(center: SIMD3<Float>, metrics: SurfaceRegionMetrics)] {
        var list: [(center: SIMD3<Float>, metrics: SurfaceRegionMetrics)] = []
        list.reserveCapacity(min(limit, cells.count))
        for obs in cells.values where !obs.isGreen {
            list.append((obs.point, obs.metrics))
            if list.count >= limit { break }
        }
        return list
    }

    /// Legacy/simple overload retained for compatibility.
    mutating func record(_ samples: [SurfaceCell: SIMD3<Float>], camera: SIMD3<Float>,
                         frameIndex: Int) -> Preview? {
        let details = samples.map { (cell, pt) in
            SurfaceSampleDetail(
                cell: cell,
                point: pt,
                confidence: 2,
                cameraDistanceM: simd_distance(camera, pt)
            )
        }
        return record(
            details: details,
            camera: camera,
            sharpness: nil,
            photographicFrame: true,
            frameIndex: frameIndex,
            trackActiveRegionChanges: false
        )
    }

    /// Rich spatial coverage update tracking confidence, distance, angle diversity, sharpness, photographic coverage, and uncertainty.
    mutating func record(
        details: [SurfaceSampleDetail],
        camera: SIMD3<Float>,
        sharpness: Double?,
        photographicFrame: Bool,
        frameIndex: Int,
        trackActiveRegionChanges: Bool = true
    ) -> Preview? {
        guard frameIndex > lastFrameIndex else { return nil }
        lastFrameIndex = frameIndex
        var changed = false
        var currentCells: Set<SurfaceCell> = []
        currentCells.reserveCapacity(details.count)

        for sample in details {
            let cell = sample.cell
            currentCells.insert(cell)
            if var observation = cells[cell] {
                let firstCam = observation.firstCamera
                observation.metrics.observe(
                    camera: camera,
                    anchor: observation.point,
                    firstCamera: firstCam,
                    confidence: sample.confidence,
                    cameraDistanceM: sample.cameraDistanceM,
                    sharpness: sharpness,
                    photographicFrame: photographicFrame
                )
                if !observation.isGreen,
                   let firstCamera = firstCam,
                   observation.metrics.meanConfidence >= Self.minimumPromotableConfidence,
                   Self.qualifies(point: sample.point, anchor: observation.point,
                                  camera: camera, firstCamera: firstCamera) {
                    observation.isGreen = true
                    observation.firstCamera = nil
                    changed = true
                }
                cells[cell] = observation
            } else if cells.count < cellLimit {
                var m = SurfaceRegionMetrics()
                m.observe(
                    camera: camera,
                    anchor: sample.point,
                    firstCamera: camera,
                    confidence: sample.confidence,
                    cameraDistanceM: sample.cameraDistanceM,
                    sharpness: sharpness,
                    photographicFrame: photographicFrame
                )
                cells[cell] = Observation(point: sample.point, firstCamera: camera, metrics: m, isGreen: false)
                changed = true
            } else if !capped {
                capped = true
                changed = true
            }
        }

        if trackActiveRegionChanges && currentCells != activeFrameCells {
            changed = true
        }
        activeFrameCells = currentCells
        guard changed else { return nil }

        // Frontier unknown regions (gray): immediate neighbor cells around yellow observations not yet seen.
        var grayFrontier: [SIMD3<Float>] = []
        var graySeen: Set<SurfaceCell> = []
        grayFrontier.reserveCapacity(min(256, details.count))
        let offsets = [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
        for cell in currentCells {
            guard let obs = cells[cell], !obs.isGreen else { continue }
            for (dx, dy, dz) in offsets {
                let nb = SurfaceCell(x: cell.x + dx, y: cell.y + dy, z: cell.z + dz)
                if cells[nb] == nil && graySeen.insert(nb).inserted {
                    grayFrontier.append(SIMD3<Float>(
                        (Float(nb.x) + 0.5) * 0.10,
                        (Float(nb.y) + 0.5) * 0.10,
                        (Float(nb.z) + 0.5) * 0.10
                    ))
                    if grayFrontier.count >= 256 { break }
                }
            }
            if grayFrontier.count >= 256 { break }
        }

        var preview = Preview(capped: capped)
        preview.gray = grayFrontier
        for (cell, observation) in cells {
            if observation.isGreen {
                preview.green.append(observation.point)
            } else {
                preview.amber.append(observation.point)
                if activeFrameCells.contains(cell) {
                    preview.blue.append(observation.point)
                }
            }
        }
        preview.stats = computeStats(blueCount: preview.blue.count, grayCount: preview.gray.count)
        return preview
    }

    private func computeStats(blueCount: Int, grayCount: Int) -> SpatialCoverageStats {
        let total = cells.count
        guard total > 0 else {
            return SpatialCoverageStats(blueCount: blueCount, grayCount: grayCount)
        }
        var green = 0, yellow = 0, photo = 0
        var confSum = 0.0, angSum = 0.0, distSum = 0.0, sharpSum = 0.0, uncSum = 0.0
        var distCount = 0, sharpCount = 0
        for obs in cells.values {
            if obs.isGreen { green += 1 } else { yellow += 1 }
            if obs.metrics.photographicCoverageCount > 0 { photo += 1 }
            confSum += obs.metrics.meanConfidence
            angSum += obs.metrics.viewingAngleDiversityDeg
            if obs.metrics.meanDistanceM > 0 {
                distSum += obs.metrics.meanDistanceM
                distCount += 1
            }
            if obs.metrics.sharpnessSamples > 0 {
                sharpSum += obs.metrics.meanSharpness
                sharpCount += 1
            }
            uncSum += obs.metrics.geometricUncertaintyM
        }
        return SpatialCoverageStats(
            observedCount: total,
            greenCount: green,
            yellowCount: yellow,
            blueCount: blueCount,
            grayCount: grayCount,
            meanConfidence: confSum / Double(total),
            meanViewingAngleDiversityDeg: angSum / Double(total),
            meanCameraDistanceM: distCount > 0 ? distSum / Double(distCount) : 0.0,
            meanSharpness: sharpCount > 0 ? sharpSum / Double(sharpCount) : 0.0,
            photographicRegionCount: photo,
            meanGeometricUncertaintyM: uncSum / Double(total),
            multiViewOverlapRatio: Double(green) / Double(total)
        )
    }

    private static func qualifies(point: SIMD3<Float>, anchor: SIMD3<Float>,
                                  camera: SIMD3<Float>, firstCamera: SIMD3<Float>) -> Bool {
        let offset = SIMD3<Double>(point) - SIMD3<Double>(anchor)
        let baseline = SIMD3<Double>(camera) - SIMD3<Double>(firstCamera)
        guard dot(offset, offset) <= maximumSampleDistance * maximumSampleDistance,
              dot(baseline, baseline) >= minimumBaseline * minimumBaseline else { return false }
        // Both rays use the same measured point, so rotating in place, moving only
        // along the ray, or observing a different sample within the cell cannot fake parallax.
        let firstRay = SIMD3<Double>(firstCamera) - SIMD3<Double>(anchor)
        let nextRay = SIMD3<Double>(camera) - SIMD3<Double>(anchor)
        let normProduct = (dot(firstRay, firstRay) * dot(nextRay, nextRay)).squareRoot()
        return normProduct > 0 && dot(firstRay, nextRay) <= maximumRayCosine * normProduct
    }

    private static func dot(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double {
        a.x * b.x + a.y * b.y + a.z * b.z
    }
}
