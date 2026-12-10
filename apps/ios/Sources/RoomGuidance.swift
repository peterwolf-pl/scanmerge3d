import Foundation
import simd

// MARK: - Studio Room Geometry JSON Schema (ARKit Y-up, meters)

struct RoomGeometryModel: Codable {
    struct Wall: Codable, Hashable {
        let id: String
        let start: [Double]
        let end: [Double]
        let thickness: Double?
        let height: Double?
        let story: Int?
    }

    struct Opening: Codable, Hashable {
        let id: String
        let wall_id: String
        let position: Double
        let width: Double
        let height: Double?
        let sill_height: Double?
    }

    struct ObjectBox: Codable, Hashable {
        let id: String
        let category: String
        let center: [Double]
        let corners: [[Double]]?
        let size: [Double]
        let yaw_rad: Double?
        let elevation_m: Double?
        let story: Int?
    }

    struct Metadata: Codable {
        let floor_y_m: Double?
    }

    struct Annotation: Codable, Identifiable, Hashable {
        let id: String
        let position_m: [Double]
        let target_kind: String
        let target_id: String?
        let note: String
        let session_id: String?
        let created_at: String
    }

    struct AprilTagMarker: Codable, Hashable {
        let tag_id: Int
        let center_m: [Double]
        let measured_size_m: Double?
    }

    let name: String
    let stem: String
    let kind: String?
    let units: String?
    let coordinate_status: String?
    let walls: [Wall]
    let doors: [Opening]?
    let windows: [Opening]?
    let openings: [Opening]?
    let objects: [ObjectBox]?
    let bounds: [Double]?
    let metadata: Metadata?
    let apriltags: [AprilTagMarker]?
    var annotations: [Annotation]?

    var floorY: Double { metadata?.floor_y_m ?? 0.0 }
}

struct RoomGeometrySummary: Codable, Identifiable, Hashable {
    let name: String
    let stem: String
    let kind: String
    let wall_count: Int
    let object_count: Int
    let annotation_count: Int
    var id: String { name }
}

struct RoomGeometryListReply: Decodable {
    let geometries: [RoomGeometrySummary]
}

struct RoomAnnotationSubmission: Encodable {
    let position_m: [Double]
    let target_kind: String
    let target_id: String?
    let note: String
    let session_id: String?
}

struct RoomAnnotationReply: Decodable {
    let saved: Bool
    let annotation: RoomGeometryModel.Annotation
    let count: Int
}

// MARK: - 3D Room Primitives (Walls & Furniture Boxes in Plan Frame)

struct RoomWallSegment {
    let id: String
    let startXZ: SIMD2<Double>
    let endXZ: SIMD2<Double>
    let length: Double
    let unitDirXZ: SIMD2<Double>
    let unitNormalXZ: SIMD2<Double>
    let thickness: Double
    let yBottom: Double
    let yTop: Double
    /// [lo, hi, yLowOpening, yHighOpening] along the wall [0, length]
    let cutoutRects: [(Double, Double, Double, Double)]
}

struct RoomObjectVolume {
    let id: String
    let category: String
    let center: SIMD3<Double> // Y is bottom of box in plan frame
    let size: SIMD3<Double>   // dx along axisU, dy height, dz along axisW
    let axisU: SIMD3<Double>  // unit XZ direction
    let axisW: SIMD3<Double>  // perpendicular unit XZ direction
}

extension RoomGeometryModel {
    func buildWallSegments() -> [RoomWallSegment] {
        let baseFloorY = floorY
        var openingsByWall: [String: [(Double, Double, Double, Double)]] = [:]
        let groups: [(String, [Opening]?)] = [("doors", doors), ("windows", windows), ("openings", openings)]
        var wallByID: [String: Wall] = [:]
        for w in walls { wallByID[w.id] = w }

        for (kind, list) in groups {
            for item in list ?? [] {
                guard let pw = wallByID[item.wall_id],
                      pw.start.count >= 2, pw.end.count >= 2 else { continue }
                let s = SIMD2(pw.start[0], pw.start[1])
                let e = SIMD2(pw.end[0], pw.end[1])
                let wlen = simd_length(e - s)
                guard wlen > 1e-4 else { continue }
                let h = max(0.5, pw.height ?? 2.6)
                let storyY = baseFloorY + Double(pw.story ?? 0) * (h + 0.15)
                let centerT = item.position * wlen
                let halfW = 0.5 * item.width
                let lo = max(0.0, centerT - halfW)
                let hi = min(wlen, centerT + halfW)
                guard hi - lo > 0.04 else { continue }
                let sill = max(0.0, item.sill_height ?? (kind == "windows" ? 0.9 : 0.0))
                let opH = max(0.1, item.height ?? (kind == "windows" ? 1.2 : 2.05))
                openingsByWall[pw.id, default: []].append((lo, hi, storyY + sill, min(storyY + h, storyY + sill + opH)))
            }
        }

        var result: [RoomWallSegment] = []
        for w in walls {
            guard w.start.count >= 2, w.end.count >= 2 else { continue }
            let s = SIMD2(w.start[0], w.start[1])
            let e = SIMD2(w.end[0], w.end[1])
            let diff = e - s
            let len = simd_length(diff)
            guard len > 0.04 else { continue }
            let u = diff / len
            let n = SIMD2(-u.y, u.x)
            let h = max(0.5, w.height ?? 2.6)
            let t = max(0.04, w.thickness ?? 0.14)
            let storyY = baseFloorY + Double(w.story ?? 0) * (h + 0.15)
            result.append(RoomWallSegment(
                id: w.id, startXZ: s, endXZ: e, length: len,
                unitDirXZ: u, unitNormalXZ: n, thickness: t,
                yBottom: storyY, yTop: storyY + h,
                cutoutRects: openingsByWall[w.id] ?? []
            ))
        }
        return result
    }

    func buildObjectVolumes() -> [RoomObjectVolume] {
        let baseFloorY = floorY
        var vols: [RoomObjectVolume] = []
        for o in objects ?? [] {
            guard o.center.count >= 2, o.size.count >= 3 else { continue }
            let dx = o.size[0], dy = o.size[1], dz = o.size[2]
            guard dx >= 0.08, dy >= 0.08, dz >= 0.08 else { continue }
            let yaw = o.yaw_rad ?? 0.0
            let ux = cos(yaw), uz = sin(yaw)
            let u = SIMD3<Double>(ux, 0, uz)
            let w = SIMD3<Double>(-uz, 0, ux)
            let elev = max(0.0, o.elevation_m ?? 0.0)
            let storyY = baseFloorY + Double(o.story ?? 0) * (2.6 + 0.15)
            vols.append(RoomObjectVolume(
                id: o.id, category: o.category,
                center: SIMD3(o.center[0], storyY + elev, o.center[1]),
                size: SIMD3(dx, dy, dz), axisU: u, axisW: w
            ))
        }
        return vols
    }
}

// MARK: - Wall & Furniture Calibration Landmarks & Rigid 4-DoF / ICP Alignment

struct CalibrationLandmark: Identifiable, Hashable {
    enum Kind: String, Hashable { case wallCorner, furniture, aprilTag, custom }
    let id: String
    let kind: Kind
    let targetID: String
    let tagID: Int?
    let label: String
    let positionPlan: SIMD3<Double>
}

extension RoomGeometryModel {
    func calibrationLandmarks() -> [CalibrationLandmark] {
        var landmarks: [CalibrationLandmark] = []
        var cornerPoints: [SIMD2<Double>] = []
        let landmarkHeightOffset = 1.0 // waist/eye calibration reference height

        func isNearExisting(_ xz: SIMD2<Double>) -> Bool {
            cornerPoints.contains { simd_length($0 - xz) < 0.18 }
        }

        for tag in apriltags ?? [] where tag.center_m.count >= 3 {
            let p = SIMD3<Double>(tag.center_m[0], tag.center_m[1], tag.center_m[2])
            landmarks.append(CalibrationLandmark(
                id: "apriltag-\(tag.tag_id)",
                kind: .aprilTag,
                targetID: "tag-\(tag.tag_id)",
                tagID: tag.tag_id,
                label: String(format: "AprilTag #%d (%.2f, %.2f, %.2f)", tag.tag_id, p.x, p.y, p.z),
                positionPlan: p
            ))
        }

        var wallCornerIndex = 1
        for w in buildWallSegments() {
            for pt in [w.startXZ, w.endXZ] {
                if !isNearExisting(pt) {
                    cornerPoints.append(pt)
                    let yRef = min(w.yTop - 0.2, w.yBottom + landmarkHeightOffset)
                    landmarks.append(CalibrationLandmark(
                        id: "wall-corner-\(wallCornerIndex)",
                        kind: .wallCorner,
                        targetID: w.id,
                        tagID: nil,
                        label: String(format: "Wall corner #%d (%.1f, %.1f)", wallCornerIndex, pt.x, pt.y),
                        positionPlan: SIMD3(pt.x, yRef, pt.y)
                    ))
                    wallCornerIndex += 1
                }
            }
        }

        for (idx, obj) in buildObjectVolumes().enumerated() {
            let topCenter = obj.center + SIMD3(0, obj.size.y, 0)
            landmarks.append(CalibrationLandmark(
                id: "obj-\(obj.id)",
                kind: .furniture,
                targetID: obj.id,
                tagID: nil,
                label: String(format: "%@ #%d (%.1f×%.1f m)", obj.category.capitalized, idx + 1, obj.size.x, obj.size.z),
                positionPlan: topCenter
            ))
        }
        return landmarks
    }

    static func resolvePickedPoint(_ rawPoint: SIMD3<Double>, from landmarks: [CalibrationLandmark], snapRadius: Double = 0.20, customIndex: Int = 1) -> CalibrationLandmark {
        // Snap horizontally or in 3D to an existing corner/AprilTag/furniture landmark if tapped close by.
        var best: CalibrationLandmark?
        var bestDist = snapRadius
        for lm in landmarks {
            let d = lm.kind == .wallCorner
                ? hypot(lm.positionPlan.x - rawPoint.x, lm.positionPlan.z - rawPoint.z)
                : simd_length(lm.positionPlan - rawPoint)
            if d <= bestDist {
                bestDist = d
                best = lm
            }
        }
        if let best { return best }
        return CalibrationLandmark(
            id: "custom-\(customIndex)-\(UUID().uuidString.prefix(6))",
            kind: .custom,
            targetID: "surface",
            tagID: nil,
            label: String(format: "Punkt 3D #%d (%.2f, %.2f, %.2f)", customIndex, rawPoint.x, rawPoint.y, rawPoint.z),
            positionPlan: rawPoint
        )
    }
}

enum RoomCalibratorError: LocalizedError {
    case insufficientPairs
    case mismatchedCounts
    case degenerateBaseline

    var errorDescription: String? {
        switch self {
        case .insufficientPairs: return "Select at least 2 wall/furniture calibration pairs."
        case .mismatchedCounts: return "Plan and live calibration point counts differ."
        case .degenerateBaseline: return "Selected calibration points are too close (< 0.35 m apart)."
        }
    }
}

struct RoomCalibrationResult {
    /// Column-vector SE(3): p_session = T_session_plan * p_plan
    let T_session_plan: simd_double4x4
    let yawRad: Double
    let translation: SIMD3<Double>
    let pairRmseM: Double
    let pairMaxErrorM: Double
    let surfaceRmseM: Double?
    let surfaceMatchRatio: Double?
}

enum RoomCalibrator {
    static let minimumPairSeparationM: Double = 0.35

    static func matrixYUp(yawRad: Double, translation: SIMD3<Double>) -> simd_double4x4 {
        let c = cos(yawRad), s = sin(yawRad)
        return simd_double4x4(columns: (
            SIMD4<Double>(c, 0, -s, 0),
            SIMD4<Double>(0, 1,  0, 0),
            SIMD4<Double>(s, 0,  c, 0),
            SIMD4<Double>(translation.x, translation.y, translation.z, 1)
        ))
    }

    static func transformPoint(_ T: simd_double4x4, _ p: SIMD3<Double>) -> SIMD3<Double> {
        let q = T * SIMD4<Double>(p.x, p.y, p.z, 1.0)
        return SIMD3(q.x, q.y, q.z)
    }

    /// Exact closed-form 4-DoF gravity-aligned rigid fit (SE(3) rotation around +Y + translation).
    static func fitGravityAlignedSE3(planPoints: [SIMD3<Double>], sessionPoints: [SIMD3<Double>]) throws -> RoomCalibrationResult {
        guard planPoints.count == sessionPoints.count else { throw RoomCalibratorError.mismatchedCounts }
        let n = planPoints.count
        guard n >= 2 else { throw RoomCalibratorError.insufficientPairs }

        var maxSepXZ = 0.0
        for i in 0..<n {
            for j in (i + 1)..<n {
                let d = hypot(planPoints[i].x - planPoints[j].x, planPoints[i].z - planPoints[j].z)
                if d > maxSepXZ { maxSepXZ = d }
            }
        }
        guard maxSepXZ >= minimumPairSeparationM else { throw RoomCalibratorError.degenerateBaseline }

        let meanA = planPoints.reduce(.zero, +) / Double(n)
        let meanB = sessionPoints.reduce(.zero, +) / Double(n)

        var cosSum = 0.0
        var sinSum = 0.0
        for i in 0..<n {
            let da = planPoints[i] - meanA
            let db = sessionPoints[i] - meanB
            cosSum += da.x * db.x + da.z * db.z
            sinSum += da.z * db.x - da.x * db.z
        }
        let yaw = atan2(sinSum, cosSum)
        let rotOnly = matrixYUp(yawRad: yaw, translation: .zero)
        let rotatedMeanA = transformPoint(rotOnly, meanA)
        let translation = meanB - rotatedMeanA
        let T = matrixYUp(yawRad: yaw, translation: translation)

        var sqSum = 0.0
        var maxErr = 0.0
        for i in 0..<n {
            let err = simd_length(transformPoint(T, planPoints[i]) - sessionPoints[i])
            sqSum += err * err
            if err > maxErr { maxErr = err }
        }
        return RoomCalibrationResult(
            T_session_plan: T, yawRad: yaw, translation: translation,
            pairRmseM: sqrt(sqSum / Double(n)), pairMaxErrorM: maxErr,
            surfaceRmseM: nil, surfaceMatchRatio: nil
        )
    }

    /// Bounded 4-DoF point-to-box refinement snapping coarse pose onto Studio walls & furniture surfaces.
    static func refineOnWallsAndObjects(
        initial: RoomCalibrationResult,
        geometry: RoomGeometryModel,
        sessionSamples: [SIMD3<Double>],
        maxMatchDistanceM: Double = 0.35,
        maxShiftM: Double = 0.40,
        maxYawDeltaRad: Double = 12.0 * .pi / 180.0,
        iterations: Int = 10
    ) -> RoomCalibrationResult {
        guard !sessionSamples.isEmpty else { return initial }
        let walls = geometry.buildWallSegments()
        let objects = geometry.buildObjectVolumes()
        guard !walls.isEmpty || !objects.isEmpty else { return initial }

        var T = initial.T_session_plan
        var finalRmse = initial.pairRmseM
        var finalMatchRatio = 0.0

        for _ in 0..<max(1, iterations) {
            let T_plan_session = simd_inverse(T)
            var matchedPlan: [SIMD3<Double>] = []
            var matchedSess: [SIMD3<Double>] = []
            var sqErrors = 0.0

            for sp in sessionSamples {
                let pp = transformPoint(T_plan_session, sp)
                if let nearest = closestSurfacePoint(pp, walls: walls, objects: objects, maxDist: maxMatchDistanceM) {
                    let d = simd_length(nearest - pp)
                    if d <= maxMatchDistanceM {
                        matchedPlan.append(nearest)
                        matchedSess.append(sp)
                        sqErrors += d * d
                    }
                }
            }

            finalMatchRatio = Double(matchedPlan.count) / Double(sessionSamples.count)
            guard matchedPlan.count >= 12,
                  let stepFit = try? fitGravityAlignedSE3(planPoints: matchedPlan, sessionPoints: matchedSess) else {
                break
            }
            let rawDeltaAngle = atan2(sin(stepFit.yawRad - initial.yawRad), cos(stepFit.yawRad - initial.yawRad))
            guard abs(rawDeltaAngle) <= maxYawDeltaRad else { break }

            // Guard against wild XZ translation drift; use initial anchor shift check.
            let candidateT = stepFit.T_session_plan
            let testCenter = matchedPlan.reduce(.zero, +) / Double(matchedPlan.count)
            let deltaAtCenter = simd_length(transformPoint(candidateT, testCenter) - transformPoint(initial.T_session_plan, testCenter))
            guard deltaAtCenter <= maxShiftM else { break }

            finalRmse = sqrt(sqErrors / Double(matchedPlan.count))
            let stepMove = simd_length(transformPoint(candidateT, testCenter) - transformPoint(T, testCenter))
            T = candidateT
            if stepMove < 0.002 { break }
        }

        let rotY = atan2(Double(T.columns.2.x), Double(T.columns.0.x))
        let trans = SIMD3<Double>(T.columns.3.x, T.columns.3.y, T.columns.3.z)
        return RoomCalibrationResult(
            T_session_plan: T, yawRad: rotY, translation: trans,
            pairRmseM: initial.pairRmseM, pairMaxErrorM: initial.pairMaxErrorM,
            surfaceRmseM: finalRmse, surfaceMatchRatio: finalMatchRatio
        )
    }

    static func closestSurfacePoint(
        _ p: SIMD3<Double>,
        walls: [RoomWallSegment],
        objects: [RoomObjectVolume],
        maxDist: Double
    ) -> SIMD3<Double>? {
        var bestDist = maxDist
        var bestPt: SIMD3<Double>?

        for w in walls {
            guard p.y >= w.yBottom - maxDist && p.y <= w.yTop + maxDist else { continue }
            let relXZ = SIMD2(p.x - w.startXZ.x, p.z - w.startXZ.y)
            let along = simd_dot(relXZ, w.unitDirXZ)
            guard along >= -maxDist && along <= w.length + maxDist else { continue }
            let perp = simd_dot(relXZ, w.unitNormalXZ)
            let halfT = 0.5 * w.thickness

            let cAlong = min(max(along, 0.0), w.length)
            let cY = min(max(p.y, w.yBottom), w.yTop)
            // Snap to closest side/cap of the wall box (prefer front/back wall face when outside).
            let cPerp: Double
            if abs(perp) >= halfT {
                cPerp = perp >= 0 ? halfT : -halfT
            } else {
                // Inside box: project to nearest face
                let dSide = halfT - abs(perp)
                let dTop = abs(w.yTop - p.y)
                if dTop < dSide {
                    let xz = w.startXZ + w.unitDirXZ * cAlong + w.unitNormalXZ * perp
                    let cand = SIMD3(xz.x, w.yTop, xz.y)
                    let dist = simd_length(cand - p)
                    if dist < bestDist { bestDist = dist; bestPt = cand }
                    continue
                }
                cPerp = perp >= 0 ? halfT : -halfT
            }
            let xz = w.startXZ + w.unitDirXZ * cAlong + w.unitNormalXZ * cPerp
            let cand = SIMD3(xz.x, cY, xz.y)
            let dist = simd_length(cand - p)
            if dist < bestDist { bestDist = dist; bestPt = cand }
        }

        for obj in objects {
            let d = p - obj.center
            let lu = simd_dot(d, obj.axisU)
            let lw = simd_dot(d, obj.axisW)
            let ly = d.y
            let hx = 0.5 * obj.size.x, hy = obj.size.y, hz = 0.5 * obj.size.z
            guard lu >= -hx - maxDist && lu <= hx + maxDist &&
                  lw >= -hz - maxDist && lw <= hz + maxDist &&
                  ly >= -maxDist && ly <= hy + maxDist else { continue }
            var cu = min(max(lu, -hx), hx)
            var cw = min(max(lw, -hz), hz)
            var cy = min(max(ly, 0.0), hy)
            if abs(lu) < hx && abs(lw) < hz && ly > 0 && ly < hy {
                // Project interior point to nearest visible face (top or side)
                let du = hx - abs(lu), dw = hz - abs(lw), dyTop = hy - ly
                if dyTop <= du && dyTop <= dw {
                    cy = hy
                } else if du <= dw {
                    cu = lu >= 0 ? hx : -hx
                } else {
                    cw = lw >= 0 ? hz : -hz
                }
            }
            let cand = obj.center + obj.axisU * cu + obj.axisW * cw + SIMD3(0, cy, 0)
            let dist = simd_length(cand - p)
            if dist < bestDist { bestDist = dist; bestPt = cand }
        }

        return bestPt
    }
}

// MARK: - Whole-Room 3D Red / Yellow / Green Surface Coverage

struct RoomSurfacePatch {
    enum State: UInt8 {
        case red = 0    // Expected surface missing geometry
        case yellow = 1 // Weak or incomplete observations
        case green = 2  // Sufficiently observed (>= 2 viewpoints >= 12° apart & >= 0.15 m baseline)
        case blue = 3   // Currently active capture region
        case gray = 4   // Unknown / unclassified region
    }

    let index: Int
    let targetKind: String
    let targetID: String
    let center: SIMD3<Float>
    let normal: SIMD3<Float>
    let c0, c1, c2, c3: SIMD3<Float>
    var state: State = .red
    var anchorPoint: SIMD3<Float> = .zero
    var firstCamera: SIMD3<Float>?
    var metrics = SurfaceRegionMetrics()
    var isCurrentCaptureRegion: Bool = false
}

struct RoomCoverageSummary: Equatable {
    let totalCount: Int
    let redCount: Int
    let yellowCount: Int
    let greenCount: Int
    let revision: Int
    var blueCount: Int = 0
    var grayCount: Int = 0
    var meanConfidence: Double = 0
    var meanViewingAngleDiversityDeg: Double = 0
    var meanCameraDistanceM: Double = 0
    var meanSharpness: Double = 0
    var photographicRegionsCount: Int = 0
    var meanGeometricUncertaintyM: Double = 0
    var missingByTarget: [String: Int] = [:]

    var greenPct: Int { totalCount > 0 ? Int(round(Double(greenCount * 100) / Double(totalCount))) : 0 }
    var yellowPct: Int { totalCount > 0 ? Int(round(Double(yellowCount * 100) / Double(totalCount))) : 0 }
    var redPct: Int { totalCount > 0 ? max(0, 100 - greenPct - yellowPct) : 0 }
}

final class RoomSurfaceCoverage {
    struct CellKey: Hashable {
        let x, y, z: Int
        init(_ p: SIMD3<Float>, step: Float) {
            x = Int(floor(p.x / step))
            y = Int(floor(p.y / step))
            z = Int(floor(p.z / step))
        }
    }

    private(set) var patches: [RoomSurfacePatch]
    private(set) var unknownRegions: [RoomSurfacePatch] = []
    private var spatialHash: [CellKey: [Int]] = [:]
    private var unknownCells: Set<CellKey> = []
    private let hashStep: Float
    private var lastFrameIndex = -1
    private(set) var revision = 0

    private static let matchMaxDistance: Float = 0.24
    private static let anchorMatchDistance: Double = 0.12
    private static let minimumBaseline: Double = 0.15
    private static let maximumRayCosine = cos(12.0 * Double.pi / 180.0)
    private static let maxUnknownRegions = 1200

    init(geometry: RoomGeometryModel, patchStep: Double = 0.25, maxPatches: Int = 9000) {
        let walls = geometry.buildWallSegments()
        let objects = geometry.buildObjectVolumes()
        var effectiveStep = max(0.15, patchStep)
        var (built, openingUnknowns) = Self.buildPatches(walls: walls, objects: objects, step: effectiveStep)
        while built.count > maxPatches && effectiveStep < 0.75 {
            effectiveStep *= 1.25
            (built, openingUnknowns) = Self.buildPatches(walls: walls, objects: objects, step: effectiveStep)
        }
        self.patches = built
        self.unknownRegions = Array(openingUnknowns.prefix(Self.maxUnknownRegions))
        let stepF = Float(max(0.25, effectiveStep))
        self.hashStep = stepF
        for p in patches {
            spatialHash[CellKey(p.center, step: stepF), default: []].append(p.index)
        }
    }

    func resetStates() {
        for i in patches.indices {
            patches[i].state = .red
            patches[i].anchorPoint = .zero
            patches[i].firstCamera = nil
            patches[i].metrics = SurfaceRegionMetrics()
            patches[i].isCurrentCaptureRegion = false
        }
        unknownRegions.removeAll(keepingCapacity: true)
        unknownCells.removeAll(keepingCapacity: true)
        lastFrameIndex = -1
        revision += 1
    }

    var summary: RoomCoverageSummary {
        var r = 0, y = 0, g = 0, b = 0
        var photo = 0
        var confSum = 0.0, angSum = 0.0, distSum = 0.0, sharpSum = 0.0, uncSum = 0.0
        var obsCount = 0, distCount = 0, sharpCount = 0
        var missingMap: [String: Int] = [:]
        for p in patches {
            if p.isCurrentCaptureRegion && p.state != .green { b += 1 }
            switch p.state {
            case .red:
                r += 1
                missingMap["\(p.targetKind):\(p.targetID)", default: 0] += 1
            case .yellow:
                y += 1
            case .green:
                g += 1
            case .blue:
                b += 1
            case .gray:
                break
            }
            if p.metrics.observationCount > 0 {
                obsCount += 1
                confSum += p.metrics.meanConfidence
                angSum += p.metrics.viewingAngleDiversityDeg
                uncSum += p.metrics.geometricUncertaintyM
                if p.metrics.photographicCoverageCount > 0 { photo += 1 }
                if p.metrics.meanDistanceM > 0 {
                    distSum += p.metrics.meanDistanceM
                    distCount += 1
                }
                if p.metrics.sharpnessSamples > 0 {
                    sharpSum += p.metrics.meanSharpness
                    sharpCount += 1
                }
            }
        }
        return RoomCoverageSummary(
            totalCount: patches.count,
            redCount: r,
            yellowCount: y,
            greenCount: g,
            revision: revision,
            blueCount: b,
            grayCount: unknownRegions.count,
            meanConfidence: obsCount > 0 ? confSum / Double(obsCount) : 0,
            meanViewingAngleDiversityDeg: obsCount > 0 ? angSum / Double(obsCount) : 0,
            meanCameraDistanceM: distCount > 0 ? distSum / Double(distCount) : 0,
            meanSharpness: sharpCount > 0 ? sharpSum / Double(sharpCount) : 0,
            photographicRegionsCount: photo,
            meanGeometricUncertaintyM: obsCount > 0 ? uncSum / Double(obsCount) : 0,
            missingByTarget: missingMap
        )
    }

    /// Prioritizes incomplete/missing expected patches for geometry-driven Next Best View suggestions.
    func nextBestViewTargets(near cameraPlan: SIMD3<Double>, limit: Int = 96) -> [NextBestViewAdvisor.SurfaceTarget] {
        var candidates: [(dist: Double, target: NextBestViewAdvisor.SurfaceTarget)] = []
        candidates.reserveCapacity(min(limit * 2, patches.count))
        for p in patches where p.state == .red || p.state == .yellow {
            let c = SIMD3<Double>(p.center)
            let d = simd_distance(c, cameraPlan)
            candidates.append((
                d,
                NextBestViewAdvisor.SurfaceTarget(
                    center: c,
                    normal: SIMD3<Double>(p.normal),
                    observationCount: p.metrics.observationCount,
                    isExpectedMissing: p.state == .red,
                    viewingAngleDiversityDeg: p.metrics.viewingAngleDiversityDeg,
                    targetLabel: "\(p.targetKind):\(p.targetID)"
                )
            ))
        }
        candidates.sort {
            if $0.target.isExpectedMissing != $1.target.isExpectedMissing {
                return !$0.target.isExpectedMissing // finish 1-angle yellow patches near camera or missing near camera
            }
            return $0.dist < $1.dist
        }
        return candidates.prefix(limit).map(\.target)
    }

    /// Legacy simple overload preserved for compatibility.
    @discardableResult
    func record(sessionSamples: [SIMD3<Float>], cameraSession: SIMD3<Float>, T_plan_session: simd_double4x4, frameIndex: Int) -> Bool {
        let camD = SIMD3<Double>(cameraSession)
        let details = sessionSamples.map { pt in
            SurfaceSampleDetail(
                cell: SurfaceCell(sample: pt),
                point: pt,
                confidence: 2,
                cameraDistanceM: Float(simd_distance(SIMD3<Double>(pt), camD))
            )
        }
        return record(
            sampleDetails: details,
            cameraSession: cameraSession,
            T_plan_session: T_plan_session,
            sharpness: nil,
            photographicFrame: true,
            frameIndex: frameIndex
        )
    }

    /// Transforms session-frame LiDAR samples into plan frame, updates 7 region metrics, current capture highlight (Blue), and unknown vs missing distinction.
    @discardableResult
    func record(
        sampleDetails: [SurfaceSampleDetail],
        cameraSession: SIMD3<Float>,
        T_plan_session: simd_double4x4,
        sharpness: Double?,
        photographicFrame: Bool,
        frameIndex: Int
    ) -> Bool {
        guard frameIndex > lastFrameIndex else { return false }
        lastFrameIndex = frameIndex
        guard !patches.isEmpty, !sampleDetails.isEmpty else { return false }

        let camPlanD = RoomCalibrator.transformPoint(T_plan_session, SIMD3<Double>(cameraSession))
        let camPlan = SIMD3<Float>(camPlanD)
        var changed = false
        var activePatchIndices = Set<Int>()

        for i in patches.indices where patches[i].isCurrentCaptureRegion {
            patches[i].isCurrentCaptureRegion = false
        }

        for sample in sampleDetails {
            let pPlanD = RoomCalibrator.transformPoint(T_plan_session, SIMD3<Double>(sample.point))
            let pPlan = SIMD3<Float>(pPlanD)
            let key = CellKey(pPlan, step: hashStep)
            var matchedExpected = false

            for dx in -1...1 {
                for dy in -1...1 {
                    for dz in -1...1 {
                        let neighbor = CellKey(x: key.x + dx, y: key.y + dy, z: key.z + dz)
                        guard let indices = spatialHash[neighbor] else { continue }
                        for idx in indices {
                            let patch = patches[idx]
                            if simd_distance(patch.center, pPlan) > Self.matchMaxDistance { continue }

                            // Require observation from the front side of the wall/furniture face.
                            let viewVec = camPlan - patch.center
                            if simd_dot(viewVec, patch.normal) <= 0.02 { continue }
                            matchedExpected = true
                            activePatchIndices.insert(idx)

                            patches[idx].metrics.observe(
                                camera: camPlan,
                                anchor: patch.state == .red ? pPlan : patch.anchorPoint,
                                firstCamera: patch.firstCamera ?? camPlan,
                                confidence: sample.confidence,
                                cameraDistanceM: sample.cameraDistanceM,
                                sharpness: sharpness,
                                photographicFrame: photographicFrame
                            )

                            guard patches[idx].state != .green else { continue }
                            if patches[idx].state == .red {
                                patches[idx].state = .yellow
                                patches[idx].anchorPoint = pPlan
                                patches[idx].firstCamera = camPlan
                                changed = true
                            } else if let firstCam = patches[idx].firstCamera,
                                      patches[idx].metrics.meanConfidence >= 1.0,
                                      Self.qualifiesSecondAngle(point: pPlan, anchor: patches[idx].anchorPoint,
                                                                camera: camPlan, firstCamera: firstCam) {
                                patches[idx].state = .green
                                patches[idx].firstCamera = nil
                                changed = true
                            }
                        }
                    }
                }
            }

            // Observations that do not fall on expected geometry are recorded as unknown/unclassified geometry (Gray).
            if !matchedExpected && unknownRegions.count < Self.maxUnknownRegions && unknownCells.insert(key).inserted {
                let half: Float = 0.08
                let n = simd_normalize(camPlan - pPlan)
                let upRef = abs(n.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
                let tangentA = simd_normalize(simd_cross(upRef, n)) * half
                let tangentB = simd_normalize(simd_cross(n, tangentA)) * half
                unknownRegions.append(RoomSurfacePatch(
                    index: unknownRegions.count,
                    targetKind: "unknown",
                    targetID: "unclassified",
                    center: pPlan,
                    normal: n,
                    c0: pPlan - tangentA - tangentB,
                    c1: pPlan + tangentA - tangentB,
                    c2: pPlan + tangentA + tangentB,
                    c3: pPlan - tangentA + tangentB,
                    state: .gray
                ))
                changed = true
            }
        }

        for idx in activePatchIndices {
            if !patches[idx].isCurrentCaptureRegion {
                patches[idx].isCurrentCaptureRegion = true
                changed = true
            }
        }

        if changed { revision += 1 }
        return changed
    }

    /// Ray-patch intersection in plan coordinates (for tap-to-mark mismatch or inspect wall/object).
    func hitTest(rayOriginPlan: SIMD3<Double>, rayDirPlan: SIMD3<Double>, maxDistance: Double = 25.0) -> (patch: RoomSurfacePatch, hitPointPlan: SIMD3<Double>)? {
        let dirNorm = simd_normalize(rayDirPlan)
        guard dirNorm.x.isFinite, dirNorm.y.isFinite, dirNorm.z.isFinite else { return nil }
        var bestT = maxDistance
        var bestIdx: Int?

        for p in patches {
            let n = SIMD3<Double>(p.normal)
            let denom = simd_dot(dirNorm, n)
            if denom >= -1e-4 { continue } // only front faces toward ray
            let c = SIMD3<Double>(p.center)
            let t = simd_dot(c - rayOriginPlan, n) / denom
            if t <= 0.05 || t >= bestT { continue }
            let hit = rayOriginPlan + dirNorm * t
            let u = SIMD3<Double>(p.c1 - p.c0)
            let v = SIMD3<Double>(p.c3 - p.c0)
            let rel = hit - SIMD3<Double>(p.c0)
            let uLen2 = simd_length_squared(u)
            let vLen2 = simd_length_squared(v)
            guard uLen2 > 1e-8, vLen2 > 1e-8 else { continue }
            let alpha = simd_dot(rel, u) / uLen2
            let beta = simd_dot(rel, v) / vLen2
            if alpha >= -0.05 && alpha <= 1.05 && beta >= -0.05 && beta <= 1.05 {
                bestT = t
                bestIdx = p.index
            }
        }
        guard let idx = bestIdx else { return nil }
        return (patches[idx], rayOriginPlan + dirNorm * bestT)
    }

    private static func qualifiesSecondAngle(point: SIMD3<Float>, anchor: SIMD3<Float>,
                                             camera: SIMD3<Float>, firstCamera: SIMD3<Float>) -> Bool {
        let offset = SIMD3<Double>(point - anchor)
        let baseline = SIMD3<Double>(camera - firstCamera)
        guard simd_length_squared(offset) <= anchorMatchDistance * anchorMatchDistance,
              simd_length_squared(baseline) >= minimumBaseline * minimumBaseline else { return false }
        let r1 = SIMD3<Double>(firstCamera - anchor)
        let r2 = SIMD3<Double>(camera - anchor)
        let normProd = sqrt(simd_length_squared(r1) * simd_length_squared(r2))
        return normProd > 0 && simd_dot(r1, r2) <= maximumRayCosine * normProd
    }

    private static func buildPatches(walls: [RoomWallSegment], objects: [RoomObjectVolume], step: Double) -> (expected: [RoomSurfacePatch], unknownOpenings: [RoomSurfacePatch]) {
        var result: [RoomSurfacePatch] = []
        var openings: [RoomSurfacePatch] = []
        var nextIdx = 0
        var nextUnknownIdx = 0

        func addQuad(kind: String, id: String, origin: SIMD3<Double>, axisA: SIMD3<Double>, axisB: SIMD3<Double>,
                     normal: SIMD3<Double>, lengthA: Double, lengthB: Double) {
            let cols = max(1, Int(ceil(lengthA / step)))
            let rows = max(1, Int(ceil(lengthB / step)))
            let da = lengthA / Double(cols)
            let db = lengthB / Double(rows)
            let nF = SIMD3<Float>(simd_normalize(normal))
            for i in 0..<cols {
                for j in 0..<rows {
                    let a0 = Double(i) * da, a1 = Double(i + 1) * da
                    let b0 = Double(j) * db, b1 = Double(j + 1) * db
                    let p0 = SIMD3<Float>(origin + axisA * a0 + axisB * b0)
                    let p1 = SIMD3<Float>(origin + axisA * a1 + axisB * b0)
                    let p2 = SIMD3<Float>(origin + axisA * a1 + axisB * b1)
                    let p3 = SIMD3<Float>(origin + axisA * a0 + axisB * b1)
                    let center = (p0 + p2) * 0.5
                    result.append(RoomSurfacePatch(
                        index: nextIdx, targetKind: kind, targetID: id,
                        center: center, normal: nF, c0: p0, c1: p1, c2: p2, c3: p3
                    ))
                    nextIdx += 1
                }
            }
        }

        // Walls (front and back faces, skipping doors/windows cutouts)
        for w in walls {
            let cols = max(1, Int(ceil(w.length / step)))
            let wallH = w.yTop - w.yBottom
            let rows = max(1, Int(ceil(wallH / step)))
            let du = w.length / Double(cols)
            let dy = wallH / Double(rows)
            let halfT = 0.5 * w.thickness
            let u3 = SIMD3<Double>(w.unitDirXZ.x, 0, w.unitDirXZ.y)
            let n3 = SIMD3<Double>(w.unitNormalXZ.x, 0, w.unitNormalXZ.y)
            let yAxis = SIMD3<Double>(0, 1, 0)

            for side in [-1.0, 1.0] {
                let offset = n3 * (side * halfT)
                let normalF = SIMD3<Float>(n3 * side)
                for i in 0..<cols {
                    let tMid = (Double(i) + 0.5) * du
                    for j in 0..<rows {
                        let yMid = w.yBottom + (Double(j) + 0.5) * dy
                        let inOpening = w.cutoutRects.contains { (lo, hi, oy0, oy1) in
                            tMid >= lo && tMid <= hi && yMid >= oy0 && yMid <= oy1
                        }
                        let base = SIMD3<Double>(w.startXZ.x, w.yBottom, w.startXZ.y) + offset
                        let p0 = SIMD3<Float>(base + u3 * (Double(i) * du) + yAxis * (Double(j) * dy))
                        let p1 = SIMD3<Float>(base + u3 * (Double(i + 1) * du) + yAxis * (Double(j) * dy))
                        let p2 = SIMD3<Float>(base + u3 * (Double(i + 1) * du) + yAxis * (Double(j + 1) * dy))
                        let p3 = SIMD3<Float>(base + u3 * (Double(i) * du) + yAxis * (Double(j + 1) * dy))
                        if inOpening {
                            if side > 0 {
                                openings.append(RoomSurfacePatch(
                                    index: nextUnknownIdx, targetKind: "opening", targetID: w.id,
                                    center: (p0 + p2) * 0.5, normal: normalF, c0: p0, c1: p1, c2: p2, c3: p3,
                                    state: .gray
                                ))
                                nextUnknownIdx += 1
                            }
                            continue
                        }
                        result.append(RoomSurfacePatch(
                            index: nextIdx, targetKind: "wall", targetID: w.id,
                            center: (p0 + p2) * 0.5, normal: normalF, c0: p0, c1: p1, c2: p2, c3: p3
                        ))
                        nextIdx += 1
                    }
                }
            }
        }

        // Furniture volumes (top + 4 sides)
        for obj in objects {
            let hx = 0.5 * obj.size.x, hy = obj.size.y, hz = 0.5 * obj.size.z
            let u = obj.axisU, w = obj.axisW, y = SIMD3<Double>(0, 1, 0)
            // Top face
            addQuad(kind: "object", id: obj.id,
                    origin: obj.center - u * hx - w * hz + y * hy,
                    axisA: u, axisB: w, normal: y, lengthA: obj.size.x, lengthB: obj.size.z)
            // +W and -W sides
            addQuad(kind: "object", id: obj.id,
                    origin: obj.center - u * hx + w * hz,
                    axisA: u, axisB: y, normal: w, lengthA: obj.size.x, lengthB: obj.size.y)
            addQuad(kind: "object", id: obj.id,
                    origin: obj.center + u * hx - w * hz,
                    axisA: -u, axisB: y, normal: -w, lengthA: obj.size.x, lengthB: obj.size.y)
            // +U and -U sides
            addQuad(kind: "object", id: obj.id,
                    origin: obj.center + u * hx - w * hz,
                    axisA: w, axisB: y, normal: u, lengthA: obj.size.z, lengthB: obj.size.y)
            addQuad(kind: "object", id: obj.id,
                    origin: obj.center - u * hx + w * hz,
                    axisA: -w, axisB: y, normal: -u, lengthA: obj.size.z, lengthB: obj.size.y)
        }

        return (result, openings)
    }
}

private extension RoomSurfaceCoverage.CellKey {
    init(x: Int, y: Int, z: Int) {
        self.x = x; self.y = y; self.z = z
    }
}
