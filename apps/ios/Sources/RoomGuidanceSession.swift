import Combine
import Foundation
import simd

struct CalibrationPair: Identifiable, Hashable {
    let id = UUID()
    let landmark: CalibrationLandmark
    let sessionPoint: SIMD3<Double>
    var tagID: Int? = nil
}

@MainActor
final class RoomGuidanceSession: ObservableObject {
    @Published private(set) var availableGeometries: [RoomGeometrySummary] = []
    @Published private(set) var loadedGeometry: RoomGeometryModel?
    @Published private(set) var landmarks: [CalibrationLandmark] = []
    @Published var selectedLandmarkID: String?
    @Published private(set) var activePlanTarget: CalibrationLandmark?
    @Published private(set) var calibrationPairs: [CalibrationPair] = []
    @Published private(set) var calibration: RoomCalibrationResult?
    @Published private(set) var coverageSummary = RoomCoverageSummary(totalCount: 0, redCount: 0, yellowCount: 0, greenCount: 0, revision: 0)
    @Published private(set) var nextBestView: NextBestViewAdvisor.Recommendation?
    @Published private(set) var annotations: [RoomGeometryModel.Annotation] = []
    @Published var viewMode: RoomViewMode = .room3D
    @Published var isPickingCalibration = true
    @Published var cameraPosePlan: simd_double4x4?
    @Published var statusNote: String?
    @Published var isBusy = false

    enum RoomViewMode: String, CaseIterable {
        case arOverlay = "AR + Room"
        case room3D = "3D Room"
    }

    private(set) var coverage: RoomSurfaceCoverage?
    private var recentCloudRing: [SIMD3<Double>] = []
    private static let cloudRingCapacity = 1600

    var isCalibrated: Bool { calibration != nil }
    var hasGeometry: Bool { loadedGeometry != nil }

    var selectedLandmark: CalibrationLandmark? {
        if let activePlanTarget { return activePlanTarget }
        guard let selectedLandmarkID else { return landmarks.first }
        return landmarks.first { $0.id == selectedLandmarkID }
    }

    func selectLandmark(id: String) {
        selectedLandmarkID = id
        if let lm = landmarks.first(where: { $0.id == id }) {
            activePlanTarget = lm
            statusNote = "3D wybrano: \(lm.label). Przejdź do AR i wskaż ten punkt."
        }
    }

    func pickCustomPointIn3D(_ pointPlan: SIMD3<Double>) {
        let resolved = RoomGeometryModel.resolvePickedPoint(
            pointPlan, from: landmarks, snapRadius: 0.22, customIndex: calibrationPairs.count + 1
        )
        activePlanTarget = resolved
        selectedLandmarkID = resolved.id
        statusNote = "3D zaznaczono: \(resolved.label). Kliknij 'Przejdź do AR →' i wskaż ten sam punkt."
    }

    func refreshList(using transfer: AutoTransferManager) async {
        isBusy = true
        defer { isBusy = false }
        do {
            availableGeometries = try await transfer.fetchRoomGeometries()
            statusNote = availableGeometries.isEmpty
                ? "No 3D room geometry on Mac yet. Generate a plan in Studio first."
                : "Found \(availableGeometries.count) room geometry file(s) on Mac."
        } catch {
            statusNote = error.localizedDescription
        }
    }

    func loadGeometry(named name: String, using transfer: AutoTransferManager) async {
        isBusy = true
        defer { isBusy = false }
        do {
            let model = try await transfer.fetchRoomGeometry(name: name)
            applyLoadedGeometry(model)
            statusNote = "Loaded \(model.stem): \(model.walls.count) walls, \(model.objects?.count ?? 0) furniture items. Pick ≥2 wall/furniture calibration points."
        } catch {
            statusNote = error.localizedDescription
        }
    }

    func applyLoadedGeometry(_ model: RoomGeometryModel) {
        loadedGeometry = model
        landmarks = model.calibrationLandmarks()
        selectedLandmarkID = nil
        activePlanTarget = nil
        calibrationPairs = []
        calibration = nil
        cameraPosePlan = nil
        annotations = model.annotations ?? []
        isPickingCalibration = true
        viewMode = .room3D
        nextBestView = nil
        let cov = RoomSurfaceCoverage(geometry: model, patchStep: 0.25)
        coverage = cov
        coverageSummary = cov.summary
    }

    func clearGeometry() {
        loadedGeometry = nil
        landmarks = []
        selectedLandmarkID = nil
        activePlanTarget = nil
        calibrationPairs = []
        calibration = nil
        coverage = nil
        cameraPosePlan = nil
        annotations = []
        isPickingCalibration = true
        coverageSummary = RoomCoverageSummary(totalCount: 0, redCount: 0, yellowCount: 0, greenCount: 0, revision: 0)
        nextBestView = nil
        statusNote = nil
    }

    func clearCalibration() {
        calibrationPairs = []
        calibration = nil
        activePlanTarget = nil
        selectedLandmarkID = nil
        cameraPosePlan = nil
        isPickingCalibration = true
        viewMode = .room3D
        nextBestView = nil
        coverage?.resetStates()
        if let cov = coverage { coverageSummary = cov.summary }
        statusNote = "Zaznacz punkt na modelu 3D, a następnie wskaż go w AR."
    }

    func startPickingAnotherPoint() {
        isPickingCalibration = true
        activePlanTarget = nil
        selectedLandmarkID = nil
        viewMode = .room3D
        statusNote = "Dotknij kolejny punkt na ścianie, meblu lub AprilTagu w modelu 3D."
    }

    func addCalibrationSample(sessionPoint: SIMD3<Double>, tagID: Int? = nil) {
        guard let landmark = selectedLandmark else {
            statusNote = "Najpierw zaznacz punkt w widoku 3D Room."
            return
        }
        // Replace if same landmark was re-picked; otherwise append.
        calibrationPairs.removeAll { $0.landmark.id == landmark.id }
        var effectiveLandmark = landmark
        if let tagID, landmark.tagID == nil {
            effectiveLandmark = CalibrationLandmark(
                id: landmark.id, kind: landmark.kind, targetID: landmark.targetID,
                tagID: tagID, label: "\(landmark.label) ↔ Tag #\(tagID)",
                positionPlan: landmark.positionPlan
            )
        }
        calibrationPairs.append(CalibrationPair(landmark: effectiveLandmark, sessionPoint: sessionPoint, tagID: tagID))
        activePlanTarget = nil
        selectedLandmarkID = nil

        recomputeCalibration()
    }

    func removeLastCalibrationPair() {
        guard !calibrationPairs.isEmpty else { return }
        calibrationPairs.removeLast()
        recomputeCalibration()
    }

    private func recomputeCalibration() {
        guard calibrationPairs.count >= 2 else {
            calibration = nil
            isPickingCalibration = true
            statusNote = "Zapisano punkt \(calibrationPairs.count)/2. Wróć do 3D Room i zaznacz drugi punkt (≥0.35 m dalej)."
            return
        }
        do {
            let result = try RoomCalibrator.fitGravityAlignedSE3(
                planPoints: calibrationPairs.map(\.landmark.positionPlan),
                sessionPoints: calibrationPairs.map(\.sessionPoint)
            )
            calibration = result
            isPickingCalibration = false
            coverage?.resetStates()
            if let cov = coverage {
                coverageSummary = cov.summary
                updateNextBestView(unreadyMarkers: [], optimalDistanceRangeM: 0.5...2.5, angularSpeedDegPerSec: 0)
            }
            let cm = Int(round(result.pairRmseM * 100.0))
            statusNote = "Skalibrowano (\(calibrationPairs.count) pkt, błąd ~\(cm) cm). Zielony/Żółty/Czerwony aktywne!"
        } catch {
            calibration = nil
            isPickingCalibration = true
            statusNote = error.localizedDescription
        }
    }

    func snapToWallsAndFurniture() {
        guard let initial = calibration, let geometry = loadedGeometry else { return }
        guard recentCloudRing.count >= 20 else {
            statusNote = "Move device slowly for a moment to gather LiDAR points first."
            return
        }
        let refined = RoomCalibrator.refineOnWallsAndObjects(
            initial: initial, geometry: geometry, sessionSamples: recentCloudRing
        )
        calibration = refined
        if let surf = refined.surfaceRmseM {
            let cm = Int(round(surf * 100.0))
            let pct = Int(round((refined.surfaceMatchRatio ?? 0) * 100.0))
            statusNote = "Snapped to walls/furniture: RMSE ~\(cm) cm (\(pct)% surface match)."
        }
    }

    func recordLiDARFrame(samples: [SIMD3<Float>], cameraPoseSession: simd_float4x4, frameIndex: Int) {
        let camPos = SIMD3<Float>(cameraPoseSession.columns.3.x, cameraPoseSession.columns.3.y, cameraPoseSession.columns.3.z)
        let details = samples.map { pt in
            SurfaceSampleDetail(cell: SurfaceCell(sample: pt), point: pt, confidence: 2, cameraDistanceM: simd_distance(camPos, pt))
        }
        recordLiDARFrame(
            sampleDetails: details,
            cameraPoseSession: cameraPoseSession,
            sharpness: nil,
            photographicFrame: true,
            unreadyMarkers: [],
            optimalDistanceRangeM: 0.5...2.5,
            angularSpeedDegPerSec: 0,
            frameIndex: frameIndex
        )
    }

    func recordLiDARFrame(
        sampleDetails: [SurfaceSampleDetail],
        cameraPoseSession: simd_float4x4,
        sharpness: Double?,
        photographicFrame: Bool,
        unreadyMarkers: [NextBestViewAdvisor.MarkerTarget],
        optimalDistanceRangeM: ClosedRange<Double>,
        angularSpeedDegPerSec: Double,
        frameIndex: Int
    ) {
        if !sampleDetails.isEmpty {
            let appendBudget = min(sampleDetails.count, 160)
            let step = max(1, sampleDetails.count / max(1, appendBudget))
            for i in stride(from: 0, to: sampleDetails.count, by: step) {
                recentCloudRing.append(SIMD3<Double>(sampleDetails[i].point))
            }
            if recentCloudRing.count > Self.cloudRingCapacity {
                recentCloudRing.removeFirst(recentCloudRing.count - Self.cloudRingCapacity)
            }
        }

        guard let cal = calibration, let cov = coverage else { return }
        let T_plan_session = simd_inverse(cal.T_session_plan)
        let poseD = simd_double4x4(
            SIMD4(Double(cameraPoseSession.columns.0.x), Double(cameraPoseSession.columns.0.y), Double(cameraPoseSession.columns.0.z), Double(cameraPoseSession.columns.0.w)),
            SIMD4(Double(cameraPoseSession.columns.1.x), Double(cameraPoseSession.columns.1.y), Double(cameraPoseSession.columns.1.z), Double(cameraPoseSession.columns.1.w)),
            SIMD4(Double(cameraPoseSession.columns.2.x), Double(cameraPoseSession.columns.2.y), Double(cameraPoseSession.columns.2.z), Double(cameraPoseSession.columns.2.w)),
            SIMD4(Double(cameraPoseSession.columns.3.x), Double(cameraPoseSession.columns.3.y), Double(cameraPoseSession.columns.3.z), Double(cameraPoseSession.columns.3.w))
        )
        cameraPosePlan = T_plan_session * poseD
        let camSess = SIMD3<Float>(cameraPoseSession.columns.3.x, cameraPoseSession.columns.3.y, cameraPoseSession.columns.3.z)
        if cov.record(
            sampleDetails: sampleDetails,
            cameraSession: camSess,
            T_plan_session: T_plan_session,
            sharpness: sharpness,
            photographicFrame: photographicFrame,
            frameIndex: frameIndex
        ) {
            coverageSummary = cov.summary
        }
        updateNextBestView(
            unreadyMarkers: unreadyMarkers,
            optimalDistanceRangeM: optimalDistanceRangeM,
            angularSpeedDegPerSec: angularSpeedDegPerSec
        )
    }

    private func updateNextBestView(
        unreadyMarkers: [NextBestViewAdvisor.MarkerTarget],
        optimalDistanceRangeM: ClosedRange<Double>,
        angularSpeedDegPerSec: Double
    ) {
        guard let cov = coverage, let pose = cameraPosePlan else {
            nextBestView = nil
            return
        }
        let camPos = SIMD3<Double>(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
        let camFwd = SIMD3<Double>(-pose.columns.2.x, -pose.columns.2.y, -pose.columns.2.z)
        let camUp = SIMD3<Double>(pose.columns.1.x, pose.columns.1.y, pose.columns.1.z)
        let targets = cov.nextBestViewTargets(near: camPos, limit: 96)
        nextBestView = NextBestViewAdvisor.recommend(
            cameraPosition: camPos,
            cameraForward: camFwd,
            cameraUp: camUp,
            targets: targets,
            unreadyMarkers: unreadyMarkers,
            optimalDistanceRangeM: optimalDistanceRangeM,
            excessiveAngularMotion: angularSpeedDegPerSec > 40.0
        )
    }

    func computePlanHit(rayOriginSession: SIMD3<Double>, rayDirSession: SIMD3<Double>) -> (kind: String, targetID: String?, pointPlan: SIMD3<Double>)? {
        guard let cal = calibration, let cov = coverage else { return nil }
        let T_plan_session = simd_inverse(cal.T_session_plan)
        let originPlan = RoomCalibrator.transformPoint(T_plan_session, rayOriginSession)
        let dir4 = T_plan_session * SIMD4<Double>(rayDirSession.x, rayDirSession.y, rayDirSession.z, 0)
        let dirPlan = SIMD3<Double>(dir4.x, dir4.y, dir4.z)
        if let hit = cov.hitTest(rayOriginPlan: originPlan, rayDirPlan: dirPlan) {
            return (hit.patch.targetKind, hit.patch.targetID, hit.hitPointPlan)
        }
        return nil
    }

    func sessionPointToPlan(_ sessionPoint: SIMD3<Double>) -> SIMD3<Double>? {
        guard let cal = calibration else { return nil }
        return RoomCalibrator.transformPoint(simd_inverse(cal.T_session_plan), sessionPoint)
    }

    func submitMismatch(
        positionPlan: SIMD3<Double>,
        kind: String,
        targetID: String?,
        note: String,
        sessionID: String?,
        using transfer: AutoTransferManager
    ) async {
        guard let geom = loadedGeometry else { return }
        isBusy = true
        defer { isBusy = false }
        let payload = RoomAnnotationSubmission(
            position_m: [positionPlan.x, positionPlan.y, positionPlan.z],
            target_kind: kind,
            target_id: targetID,
            note: note,
            session_id: sessionID
        )
        do {
            let reply = try await transfer.submitRoomAnnotation(name: geom.name, annotation: payload)
            annotations.append(reply.annotation)
            statusNote = "Flagged correction to Studio (\(reply.count) total)."
        } catch {
            statusNote = "Mismatch save failed: \(error.localizedDescription)"
        }
    }
}
