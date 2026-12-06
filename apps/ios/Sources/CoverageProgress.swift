import Foundation

struct SurfaceCell: Hashable {
    let x, y, z: Int

    init(sample: SIMD3<Float>) {
        x = Int(floor(Double(sample.x) / 0.10))
        y = Int(floor(Double(sample.y) / 0.10))
        z = Int(floor(Double(sample.z) / 0.10))
    }
}

/// Live guidance for sampled locations, not surface reconstruction or validation.
struct CoverageProgress {
    struct Preview: Equatable {
        let id = UUID()
        var amber: [SIMD3<Float>] = []
        var green: [SIMD3<Float>] = []
        var capped = false
    }

    private struct Observation {
        let point: SIMD3<Float>
        var firstCamera: SIMD3<Float>? // nil after a qualifying second view
    }

    private var cells: [SurfaceCell: Observation] = [:]
    private var lastFrameIndex = -1
    private var capped = false
    private let cellLimit: Int
    private static let maximumSampleDistance = 0.06 // meters from the first observed point
    private static let minimumBaseline = 0.12 // meters between camera centers
    private static let maximumRayCosine = cos(12 * Double.pi / 180)

    init(cellLimit: Int = 50_000) {
        self.cellLimit = cellLimit
    }

    mutating func reset() {
        self = CoverageProgress(cellLimit: cellLimit)
    }

    /// Each saved frame contributes at most one sample per cell. Replays cannot promote cells.
    /// A snapshot is returned only when visible guidance changes.
    mutating func record(_ samples: [SurfaceCell: SIMD3<Float>], camera: SIMD3<Float>,
                         frameIndex: Int) -> Preview? {
        guard frameIndex > lastFrameIndex else { return nil }
        lastFrameIndex = frameIndex
        var changed = false
        for (cell, point) in samples {
            if let observation = cells[cell] {
                if let firstCamera = observation.firstCamera,
                   Self.qualifies(point: point, anchor: observation.point,
                                  camera: camera, firstCamera: firstCamera) {
                    cells[cell]?.firstCamera = nil
                    changed = true
                }
            } else if cells.count < cellLimit {
                cells[cell] = Observation(point: point, firstCamera: camera)
                changed = true
            } else if !capped {
                capped = true
                changed = true
            }
        }
        guard changed else { return nil }
        var preview = Preview(capped: capped)
        for observation in cells.values {
            if observation.firstCamera == nil {
                preview.green.append(observation.point)
            } else {
                preview.amber.append(observation.point)
            }
        }
        return preview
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
