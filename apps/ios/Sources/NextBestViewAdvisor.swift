import Foundation
import simd

/// Lightweight geometry-driven Next Best View (NBV) advisor (Phase 4.2).
/// Computes actionable guidance strictly from observed surface metrics, expected geometry, and marker states.
enum NextBestViewAdvisor {
    enum Action: String, Codable, CaseIterable, Equatable {
        case moveLeft = "Move left"
        case moveRight = "Move right"
        case moveCloser = "Move closer"
        case moveFartherAway = "Move farther away"
        case rotateSlowly = "Rotate slowly"
        case scanUpperSurfaces = "Scan upper surfaces"
        case scanLowerSurfaces = "Scan lower surfaces"
        case captureOppositeSide = "Capture opposite side"
        case revisitAprilTag = "Revisit AprilTag"
        case captureInsufficientArea = "Capture insufficiently observed area"
    }

    struct SurfaceTarget: Equatable {
        let center: SIMD3<Double>
        let normal: SIMD3<Double>?
        let observationCount: Int
        let isExpectedMissing: Bool
        let viewingAngleDiversityDeg: Double
        let targetLabel: String?
    }

    struct MarkerTarget: Equatable {
        let id: Int
        let position: SIMD3<Double>?
        let status: TagReadinessTracker.MarkerStatus
        let qualityScore: Double
    }

    struct Recommendation: Equatable {
        let action: Action
        let headline: String
        let reason: String
        let targetPoint: SIMD3<Double>?
        let priority: Double
    }

    static func recommend(
        cameraPosition: SIMD3<Double>,
        cameraForward: SIMD3<Double>,
        cameraUp: SIMD3<Double> = SIMD3<Double>(0, 1, 0),
        targets: [SurfaceTarget],
        unreadyMarkers: [MarkerTarget] = [],
        optimalDistanceRangeM: ClosedRange<Double> = 0.50...2.50,
        excessiveAngularMotion: Bool = false
    ) -> Recommendation? {
        guard cameraPosition.x.isFinite, cameraPosition.y.isFinite, cameraPosition.z.isFinite else {
            return nil
        }

        if excessiveAngularMotion {
            return Recommendation(
                action: .rotateSlowly,
                headline: Action.rotateSlowly.rawValue,
                reason: "Angular speed is high for sharp RGB + parallax alignment.",
                targetPoint: nil,
                priority: 100.0
            )
        }

        let fwdLen = simd_length(cameraForward)
        let fwd = fwdLen > 1e-6 ? (cameraForward / fwdLen) : SIMD3<Double>(0, 0, -1)
        var right = simd_cross(fwd, cameraUp)
        let rLen = simd_length(right)
        if rLen > 1e-6 {
            right /= rLen
        } else {
            right = SIMD3<Double>(1, 0, 0)
        }

        // Prioritize AprilTags needing baseline/observations when already detected in session.
        if let weakTag = unreadyMarkers
            .filter({ $0.status == .weakGeometry || $0.status == .insufficientObservations || $0.status == .detected })
            .sorted(by: { $0.qualityScore < $1.qualityScore })
            .first,
           targets.isEmpty || weakTag.status == .weakGeometry {
            let statusDesc = weakTag.status.rawValue.lowercased()
            return Recommendation(
                action: .revisitAprilTag,
                headline: "Revisit AprilTag #\(weakTag.id)",
                reason: "Tag #\(weakTag.id) is \(statusDesc); step sideways >=15 cm to widen triangulation baseline.",
                targetPoint: weakTag.position,
                priority: 90.0
            )
        }

        // Score incomplete/missing geometric targets by visibility relevance & deficit severity.
        var bestTarget: SurfaceTarget?
        var bestScore = -Double.infinity
        for t in targets {
            let delta = t.center - cameraPosition
            let dist = simd_length(delta)
            guard dist.isFinite, dist > 0.05 else { continue }
            let dir = delta / dist
            let alignment = simd_dot(dir, fwd) // [-1, 1]
            let severity = t.isExpectedMissing ? 2.5 : (t.observationCount <= 1 ? 2.0 : 1.3)
            let closeness = 1.0 / (0.6 + dist)
            let frontBonus = max(0.25, (alignment + 1.2) * 0.6)
            let score = severity * closeness * frontBonus
            if score > bestScore {
                bestScore = score
                bestTarget = t
            }
        }

        if let tag = unreadyMarkers.first(where: { $0.status == .weakGeometry || $0.status == .insufficientObservations }),
           bestTarget == nil {
            return Recommendation(
                action: .revisitAprilTag,
                headline: "Revisit AprilTag #\(tag.id)",
                reason: "Marker #\(tag.id) needs wider multi-view baseline before registration.",
                targetPoint: tag.position,
                priority: 80.0
            )
        }

        guard let target = bestTarget else { return nil }
        let delta = target.center - cameraPosition
        let dist = max(0.05, simd_length(delta))
        let dir = delta / dist
        let forwardDot = simd_dot(dir, fwd)
        let rightDot = simd_dot(dir, right)
        let verticalDelta = target.center.y - cameraPosition.y
        let regionLabel = target.targetLabel ?? "surface region"

        // 1) Back-facing expected surface (opposite side of pillar / furniture / machine).
        if let n = target.normal, simd_length_squared(n) > 1e-6 {
            let unitN = simd_normalize(n)
            let viewFromTarget = (cameraPosition - target.center) / dist
            if simd_dot(viewFromTarget, unitN) < -0.34 {
                return Recommendation(
                    action: .captureOppositeSide,
                    headline: Action.captureOppositeSide.rawValue,
                    reason: "\(regionLabel) faces away from camera; walk around to image its opposite face.",
                    targetPoint: target.center,
                    priority: 85.0
                )
            }
        }

        // 2) Vertical elevation deficit when target is above upper / below lower threshold.
        if verticalDelta > 0.55 && abs(rightDot) < 0.75 {
            return Recommendation(
                action: .scanUpperSurfaces,
                headline: Action.scanUpperSurfaces.rawValue,
                reason: String(format: "Unobserved %@ lies %.2f m above camera level.", regionLabel, verticalDelta),
                targetPoint: target.center,
                priority: 75.0
            )
        }
        if verticalDelta < -0.45 && abs(rightDot) < 0.75 {
            return Recommendation(
                action: .scanLowerSurfaces,
                headline: Action.scanLowerSurfaces.rawValue,
                reason: String(format: "Unobserved %@ lies %.2f m below camera level.", regionLabel, -verticalDelta),
                targetPoint: target.center,
                priority: 74.0
            )
        }

        // 3) Range outside optimal sensor band (too close or too far).
        if forwardDot > 0.35 && dist < optimalDistanceRangeM.lowerBound {
            return Recommendation(
                action: .moveFartherAway,
                headline: Action.moveFartherAway.rawValue,
                reason: String(format: "Target distance %.2f m is closer than %.2f m minimum band.", dist, optimalDistanceRangeM.lowerBound),
                targetPoint: target.center,
                priority: 72.0
            )
        }
        if forwardDot > 0.35 && dist > optimalDistanceRangeM.upperBound {
            return Recommendation(
                action: .moveCloser,
                headline: Action.moveCloser.rawValue,
                reason: String(format: "Target distance %.2f m exceeds %.2f m optimal range.", dist, optimalDistanceRangeM.upperBound),
                targetPoint: target.center,
                priority: 70.0
            )
        }

        // 4) Target behind or far to the side -> rotate slowly toward it.
        if forwardDot < 0.25 {
            let turnSide = rightDot >= 0 ? "right" : "left"
            return Recommendation(
                action: .rotateSlowly,
                headline: "Rotate slowly \(turnSide)",
                reason: "Incomplete \(regionLabel) is outside the current forward view.",
                targetPoint: target.center,
                priority: 68.0
            )
        }

        // 5) Lateral baseline parallax step for weak/1-angle region vs off-axis missing patch.
        if !target.isExpectedMissing && target.observationCount == 1 && target.viewingAngleDiversityDeg < 12.0 {
            let stepAction: Action = rightDot >= 0 ? .moveLeft : .moveRight
            return Recommendation(
                action: stepAction,
                headline: "\(stepAction.rawValue) for parallax",
                reason: "\(regionLabel) has 1 angle (0° diversity); shift sideways >=15 cm to close >=12° baseline.",
                targetPoint: target.center,
                priority: 65.0
            )
        }
        if abs(rightDot) >= 0.22 {
            let shiftAction: Action = rightDot < 0 ? .moveLeft : .moveRight
            return Recommendation(
                action: shiftAction,
                headline: shiftAction.rawValue,
                reason: "\(regionLabel) sits laterally in view; shift \(rightDot < 0 ? "left" : "right") to frame cleanly.",
                targetPoint: target.center,
                priority: 60.0
            )
        }

        // 6) Fallback weak area in front needing extra views/sharpness.
        if let weakTag = unreadyMarkers.first(where: {
            $0.status == .detected || $0.status == .insufficientObservations || $0.status == .weakGeometry
        }) {
            return Recommendation(
                action: .revisitAprilTag,
                headline: "Revisit AprilTag #\(weakTag.id)",
                reason: "Marker #\(weakTag.id) is \(weakTag.status.rawValue.lowercased()); capture wider viewpoints.",
                targetPoint: weakTag.position,
                priority: 58.0
            )
        }

        return Recommendation(
            action: .captureInsufficientArea,
            headline: Action.captureInsufficientArea.rawValue,
            reason: "\(regionLabel) has \(target.observationCount) observation(s) and needs multi-angle LiDAR/photo coverage.",
            targetPoint: target.center,
            priority: 55.0
        )
    }
}
