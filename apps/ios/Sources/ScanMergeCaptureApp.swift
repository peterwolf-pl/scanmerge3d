import SwiftUI
import ARKit
import SceneKit
import UIKit

@main
struct ScanMergeCaptureApp: App {
    var body: some Scene {
        WindowGroup { CaptureView() }
    }
}

private enum CoveragePalette {
    static let amber = UIColor(red: 1, green: 0.72, blue: 0.14, alpha: 1)
    static let green = UIColor.systemGreen
    static let blue = UIColor.systemBlue
    static let gray = UIColor(white: 0.60, alpha: 0.65)
}

struct CameraPreview: UIViewRepresentable {
    let session: ARSession
    let coverage: CoverageProgress.Preview
    var guide: RoomGuidanceSession? = nil
    var roomRevision: Int = 0
    var roomCalibrated: Bool = false
    var roomPairsCount: Int = 0
    var roomAnnotationsCount: Int = 0
    var onTapARPoint: ((CGPoint, CGSize, UIInterfaceOrientation, SIMD3<Double>?) -> Void)? = nil

    final class Coordinator: NSObject {
        let weakNode = SCNNode()
        let observedNode = SCNNode()
        let currentNode = SCNNode()
        let unknownNode = SCNNode()
        let sessionPinsNode = SCNNode()
        let roomRootNode = SCNNode()
        let roomWireNode = SCNNode()
        let roomRedNode = SCNNode()
        let roomYellowNode = SCNNode()
        let roomGreenNode = SCNNode()
        let roomBlueNode = SCNNode()
        let roomGrayNode = SCNNode()
        let roomMarkersNode = SCNNode()
        var displayedPreview: UUID?
        var lastGeometryKey: String?
        var lastRoomRevision = -1
        var lastPairsCount = -1
        var lastAnnotationsCount = -1
        var onTapARPoint: ((CGPoint, CGSize, UIInterfaceOrientation, SIMD3<Double>?) -> Void)?
        weak var arView: ARSCNView?

        @objc func handleTap(_ recognizer: UITapGestureRecognizer) {
            guard let view = arView, view.bounds.width > 0, view.bounds.height > 0 else { return }
            let loc = recognizer.location(in: view)
            let norm = CGPoint(x: loc.x / view.bounds.width, y: loc.y / view.bounds.height)
            let orient = view.window?.windowScene?.interfaceOrientation ?? .portrait
            var rayPt: SIMD3<Double>?
            if let q = view.raycastQuery(from: loc, allowing: .estimatedPlane, alignment: .any),
               let first = view.session.raycast(q).first {
                let c = first.worldTransform.columns.3
                rayPt = SIMD3<Double>(Double(c.x), Double(c.y), Double(c.z))
            }
            onTapARPoint?(norm, view.bounds.size, orient, rayPt)
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.automaticallyUpdatesLighting = false
        let c = context.coordinator
        c.arView = view
        c.onTapARPoint = onTapARPoint
        view.scene.rootNode.addChildNode(c.weakNode)
        view.scene.rootNode.addChildNode(c.observedNode)
        view.scene.rootNode.addChildNode(c.currentNode)
        view.scene.rootNode.addChildNode(c.unknownNode)
        view.scene.rootNode.addChildNode(c.sessionPinsNode)
        c.roomRootNode.addChildNode(c.roomRedNode)
        c.roomRootNode.addChildNode(c.roomYellowNode)
        c.roomRootNode.addChildNode(c.roomGreenNode)
        c.roomRootNode.addChildNode(c.roomBlueNode)
        c.roomRootNode.addChildNode(c.roomGrayNode)
        c.roomRootNode.addChildNode(c.roomWireNode)
        c.roomRootNode.addChildNode(c.roomMarkersNode)
        c.roomRootNode.isHidden = true
        view.scene.rootNode.addChildNode(c.roomRootNode)
        let tap = UITapGestureRecognizer(target: c, action: #selector(Coordinator.handleTap(_:)))
        view.addGestureRecognizer(tap)
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {
        let coordinator = context.coordinator
        coordinator.onTapARPoint = onTapARPoint

        if let guide {
            if guide.calibrationPairs.count != coordinator.lastPairsCount {
                coordinator.lastPairsCount = guide.calibrationPairs.count
                RoomSceneBuilder.syncSessionPins(into: coordinator.sessionPinsNode, pairs: guide.calibrationPairs)
            }
        } else if coordinator.lastPairsCount != 0 {
            coordinator.lastPairsCount = 0
            RoomSceneBuilder.syncSessionPins(into: coordinator.sessionPinsNode, pairs: [])
        }

        if let guide, guide.isCalibrated, let cal = guide.calibration, let cov = guide.coverage {
            coordinator.weakNode.isHidden = true
            coordinator.observedNode.isHidden = true
            coordinator.currentNode.isHidden = true
            coordinator.unknownNode.isHidden = true
            coordinator.roomRootNode.isHidden = false
            coordinator.roomRootNode.simdTransform = RoomSceneBuilder.float4x4(from: cal.T_session_plan)

            let geom = guide.loadedGeometry
            let geomKey = geom.map { "\($0.name):\($0.walls.count):\($0.objects?.count ?? 0)" }
            if geomKey != coordinator.lastGeometryKey {
                coordinator.lastGeometryKey = geomKey
                coordinator.roomWireNode.geometry = geom.flatMap { RoomSceneBuilder.buildWireframe(geometry: $0) }
                coordinator.lastRoomRevision = -1
            }

            let rev = guide.coverageSummary.revision
            if rev != coordinator.lastRoomRevision {
                coordinator.lastRoomRevision = rev
                let buckets = RoomSceneBuilder.buildPatchBuckets(
                    patches: cov.patches,
                    unknownRegions: cov.unknownRegions,
                    alpha: 0.44,
                    doubleSided: false
                )
                coordinator.roomRedNode.geometry = buckets.red
                coordinator.roomYellowNode.geometry = buckets.yellow
                coordinator.roomGreenNode.geometry = buckets.green
                coordinator.roomBlueNode.geometry = buckets.blue
                coordinator.roomGrayNode.geometry = buckets.gray
            }

            if guide.annotations.count != coordinator.lastAnnotationsCount {
                coordinator.lastAnnotationsCount = guide.annotations.count
                RoomSceneBuilder.syncLandmarksAndAnnotations(
                    into: coordinator.roomMarkersNode,
                    landmarks: [], activeTarget: nil, matchedPairs: [],
                    annotations: guide.annotations, showLandmarks: false
                )
            }
        } else {
            coordinator.roomRootNode.isHidden = true
            coordinator.weakNode.isHidden = false
            coordinator.observedNode.isHidden = false
            coordinator.currentNode.isHidden = false
            coordinator.unknownNode.isHidden = false
            if coordinator.displayedPreview != coverage.id {
                coordinator.displayedPreview = coverage.id
                coordinator.weakNode.geometry = Self.makeCoverageGeometry(coverage.amber, color: CoveragePalette.amber)
                coordinator.observedNode.geometry = Self.makeCoverageGeometry(coverage.green, color: CoveragePalette.green)
                coordinator.currentNode.geometry = Self.makeCoverageGeometry(coverage.blue, color: CoveragePalette.blue)
                coordinator.unknownNode.geometry = Self.makeCoverageGeometry(coverage.gray, color: CoveragePalette.gray)
            }
        }
    }

    private static func makeCoverageGeometry(_ points: [SIMD3<Float>], color: UIColor) -> SCNGeometry? {
        guard !points.isEmpty else { return nil }
        // Upload the already grouped positions without converting each vertex on the UI thread.
        let vertices = SCNGeometrySource(data: points.withUnsafeBytes { Data($0) }, semantic: .vertex,
                                         vectorCount: points.count, usesFloatComponents: true,
                                         componentsPerVector: 3, bytesPerComponent: MemoryLayout<Float>.size,
                                         dataOffset: 0, dataStride: MemoryLayout<SIMD3<Float>>.stride)
        let marks = SCNGeometryElement(data: nil, primitiveType: .point, primitiveCount: points.count,
                                       bytesPerIndex: MemoryLayout<UInt32>.size)
        marks.pointSize = 0.025
        marks.minimumPointScreenSpaceRadius = 6
        marks.maximumPointScreenSpaceRadius = 10
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = color
        let geometry = SCNGeometry(sources: [vertices], elements: [marks])
        geometry.materials = [material]
        return geometry
    }
}

struct CaptureView: View {
    @StateObject private var capture = CaptureController()
    @StateObject private var transfer = AutoTransferManager()
    @StateObject private var roomPlan = RoomPlanSessionModel()
    @StateObject private var roomGuide = RoomGuidanceSession()
    private enum Subject { case room, quickPlan, object }
    @State private var subject = Subject.room
    @StateObject private var object = ObjectPhotoCapture()
    @State private var label = "Room 01"
    @State private var showOptions = false
    @State private var showTransfer = false
    @State private var showRoomPicker = false
    @State private var completionReport: CaptureCompletionReport?
    @State private var mismatchDraft: MismatchDraft?
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        VStack(spacing: 0) {
            Picker("Capture subject", selection: $subject) {
                Text("Room scan").tag(Subject.room)
                Text("Quick Plan").tag(Subject.quickPlan)
                Text("Object photos").tag(Subject.object)
            }.pickerStyle(.segmented).padding(.horizontal, 8)
                .disabled(capture.active || capture.finishing || roomPlan.active || object.active || object.busy)
            switch subject {
            case .room: roomView
            case .quickPlan:
                RoomPlanCaptureView(model: roomPlan, transfer: transfer, onUseAsGuide: { geom in
                    roomGuide.applyLoadedGeometry(geom)
                    subject = .room
                    capture.preparePreviewIfNeeded()
                }, onOpenTransfer: { showTransfer = true })
            case .object:
                ObjectPhotoView(capture: object, transfer: transfer, onOpenTransfer: { showTransfer = true })
            }
        }
        .preferredColorScheme(.dark)
        .sheet(isPresented: $showTransfer) { TransferView(manager: transfer) }
        .onAppear {
            capture.onSessionCompleted = { url in
                transfer.enqueueCompletedSession(at: url)
            }
            object.onTakeCompleted = { url in
                transfer.enqueueCompletedSession(at: url)
            }
            capture.onGuidanceFrame = { details, pose, unreadyMarkers, range, angularSpeed, idx in
                roomGuide.recordLiDARFrame(
                    sampleDetails: details,
                    cameraPoseSession: pose,
                    sharpness: nil,
                    photographicFrame: capture.active,
                    unreadyMarkers: unreadyMarkers,
                    optimalDistanceRangeM: range,
                    angularSpeedDegPerSec: angularSpeed,
                    frameIndex: idx
                )
            }
            transfer.startDiscovery()
            if transfer.isConfigured { transfer.syncPendingIfReady() }
        }
        .onOpenURL { url in
            if transfer.handlePairingURL(url) {
                showTransfer = true
            }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active {
                capture.stop(reason: "app inactive")
                capture.pausePreview()
                object.stop("app inactive")
                roomPlan.cancelScanning()
                transfer.stopDiscovery()
            } else {
                transfer.startDiscovery()
                if transfer.isConfigured { transfer.syncPendingIfReady() }
                if subject == .room && roomGuide.hasGeometry { capture.preparePreviewIfNeeded() }
            }
        }
    }

    private var roomView: some View {
        GeometryReader { proxy in
            let sideBySide = proxy.size.width >= 500 && proxy.size.height <= 440
            let layout = sideBySide ? AnyLayout(HStackLayout(spacing: 8)) : AnyLayout(VStackLayout(spacing: 8))
            // Preserve the camera view (and its SceneKit nodes) when the layout changes.
            layout {
                ZStack {
                    CameraPreview(
                        session: capture.session,
                        coverage: capture.coveragePreview,
                        guide: roomGuide,
                        roomRevision: roomGuide.coverageSummary.revision,
                        roomCalibrated: roomGuide.isCalibrated,
                        roomPairsCount: roomGuide.calibrationPairs.count,
                        roomAnnotationsCount: roomGuide.annotations.count
                    ) { norm, vpSize, orient, rayPt in
                        handleARTap(at: norm, viewportSize: vpSize, orientation: orient, raycastFallback: rayPt)
                    }
                    .opacity(roomGuide.hasGeometry && roomGuide.viewMode == .room3D ? 0.01 : 1.0)

                    if roomGuide.viewMode == .arOverlay || !roomGuide.hasGeometry {
                        liveAprilTagOverlay
                    }

                    if roomGuide.hasGeometry && roomGuide.viewMode == .room3D {
                        RoomOverview3DView(
                            guide: roomGuide,
                            onSelectLandmark: { id in roomGuide.selectLandmark(id: id) },
                            onPickPoint3D: { pt in roomGuide.pickCustomPointIn3D(pt) },
                            onTapMismatchPoint: { pt in
                                if roomGuide.isCalibrated {
                                    mismatchDraft = MismatchDraft(positionPlan: pt, targetKind: "spot", targetID: nil)
                                }
                            }
                        )
                    }

                    if roomGuide.hasGeometry {
                        roomViewportOverlay
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .accessibilityLabel("Live scan viewport")

                VStack(spacing: 6) {
                    ViewThatFits(in: .vertical) {
                        scanHUD.fixedSize(horizontal: false, vertical: true)
                        ScrollView { scanHUD }
                    }
                    .frame(maxHeight: sideBySide ? .infinity : min(155, proxy.size.height * 0.34))
                    actionBar
                        .fixedSize(horizontal: false, vertical: true)
                }
                .frame(width: sideBySide ? min(290, proxy.size.width * 0.44) : nil)
            }
            .padding(8)
        }
        .sheet(isPresented: $showOptions) { options }
        .sheet(isPresented: $showRoomPicker) { RoomGeometryPickerSheet(guide: roomGuide, transfer: transfer) }
        .sheet(item: $mismatchDraft) { draft in
            MismatchAnnotationSheet(draft: draft, guide: roomGuide, transfer: transfer, sessionID: capture.sessionIDString)
        }
        .sheet(isPresented: Binding(
            get: { completionReport != nil },
            set: { shown in if !shown { completionReport = nil } }
        )) {
            if let report = completionReport {
                CaptureCompletionReviewSheet(
                    report: report,
                    onResume: {
                        completionReport = nil
                        capture.resumeFromCompletionReview()
                    },
                    onFinalize: {
                        completionReport = nil
                        capture.finalizeReviewedSession(reason: "operator")
                    }
                )
            }
        }
        .onChange(of: roomGuide.loadedGeometry?.name) { _, newName in
            if newName != nil { capture.preparePreviewIfNeeded() }
        }
    }

    private func currentInterfaceOrientation() -> UIInterfaceOrientation {
        UIApplication.shared.connectedScenes
            .compactMap { ($0 as? UIWindowScene)?.interfaceOrientation }
            .first ?? .portrait
    }

    private var liveAprilTagOverlay: some View {
        GeometryReader { geo in
            let orient = currentInterfaceOrientation()
            let vp = geo.size
            ForEach(capture.liveTagOverlays) { tag in
                let corners = tag.imageCornersNorm.compactMap {
                    capture.projectImagePointToViewport($0, viewportSize: vp, orientation: orient)
                }
                let center = capture.projectImagePointToViewport(tag.imageCenterNorm, viewportSize: vp, orientation: orient)
                ZStack {
                    if corners.count == 4 {
                        Path { path in
                            path.move(to: corners[0])
                            for c in corners.dropFirst() { path.addLine(to: c) }
                            path.closeSubpath()
                        }
                        .stroke(Color.mint, lineWidth: 2.5)
                    }
                    if let center {
                        Button {
                            guard roomGuide.hasGeometry, roomGuide.isPickingCalibration || !roomGuide.isCalibrated else { return }
                            if let pt = tag.sessionPoint
                                ?? capture.sampleCalibrationPoint(
                                    normalizedScreenPoint: CGPoint(x: center.x / max(1, vp.width), y: center.y / max(1, vp.height)),
                                    viewportSize: vp, orientation: orient) {
                                roomGuide.addCalibrationSample(sessionPoint: pt, tagID: tag.id)
                            } else {
                                roomGuide.statusNote = "Tag #\(tag.id) widoczny, ale brak głębi LiDAR — podejdź nieco bliżej."
                            }
                        } label: {
                            Text("Tag #\(tag.id)")
                                .font(.caption2.bold())
                                .padding(.horizontal, 6)
                                .padding(.vertical, 3)
                                .background(Color.teal.opacity(0.9), in: Capsule())
                                .foregroundStyle(.white)
                        }
                        .position(x: center.x, y: max(16, center.y - 18))
                    }
                }
            }
        }
        .allowsHitTesting(roomGuide.hasGeometry && (roomGuide.isPickingCalibration || !roomGuide.isCalibrated))
    }

    @ViewBuilder
    private var roomViewportOverlay: some View {
        VStack {
            HStack {
                Picker("View", selection: $roomGuide.viewMode) {
                    ForEach(RoomGuidanceSession.RoomViewMode.allCases, id: \.self) { m in
                        Text(m.rawValue).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .frame(maxWidth: 190)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 8))

                Spacer()

                if roomGuide.isCalibrated && !roomGuide.isPickingCalibration {
                    Button {
                        flagMismatchFromCrosshair()
                    } label: {
                        Label("Mismatch", systemImage: "exclamationmark.triangle.fill")
                            .font(.caption.weight(.semibold))
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.orange)
                }
            }
            .padding(8)

            Spacer()

            if roomGuide.viewMode == .arOverlay {
                Circle()
                    .strokeBorder(roomGuide.isCalibrated && !roomGuide.isPickingCalibration ? Color.orange : Color.cyan, lineWidth: 2)
                    .frame(width: 24, height: 24)
                    .overlay(Circle().fill(.white).frame(width: 4, height: 4))
                    .allowsHitTesting(false)
            }

            Spacer()

            if roomGuide.isPickingCalibration || !roomGuide.isCalibrated {
                calibrationPanel
                    .padding(8)
            }
        }
    }

    private var calibrationPanel: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Kalibracja (\(roomGuide.calibrationPairs.count)/2+ par)")
                    .font(.caption.weight(.bold))
                Spacer()
                if !roomGuide.calibrationPairs.isEmpty {
                    Button("Cofnij") { roomGuide.removeLastCalibrationPair() }
                        .font(.caption2)
                }
                if roomGuide.isCalibrated {
                    Button("Gotowe") { roomGuide.isPickingCalibration = false }
                        .font(.caption2.bold())
                }
            }

            if roomGuide.viewMode == .room3D {
                if let target = roomGuide.activePlanTarget {
                    Text("3D zaznaczono: \(target.label)")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.yellow)
                        .lineLimit(1)
                    Button {
                        roomGuide.viewMode = .arOverlay
                    } label: {
                        Label("Przejdź do AR i kliknij ten punkt →", systemImage: "camera.viewfinder")
                            .font(.caption.weight(.bold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.pink)
                } else {
                    Text("Krok 1/2: Dotknij punkt na ścianie, meblu lub AprilTagu w modelu 3D")
                        .font(.caption2)
                        .foregroundStyle(.cyan)
                }
                if !roomGuide.landmarks.isEmpty {
                    Picker("Lub wybierz z listy", selection: Binding(
                        get: { roomGuide.selectedLandmarkID },
                        set: { if let id = $0 { roomGuide.selectLandmark(id: id) } }
                    )) {
                        Text("— wybierz narożnik / mebel / tag —").tag(nil as String?)
                        ForEach(roomGuide.landmarks) { lm in
                            let done = roomGuide.calibrationPairs.contains { $0.landmark.id == lm.id }
                            Text((done ? "✓ " : "") + lm.label).tag(Optional(lm.id))
                        }
                    }
                    .pickerStyle(.menu)
                    .tint(.cyan)
                }
            } else {
                // AR view: match the picked 3D point in physical space (tap wall/furniture or detected AprilTag)
                if let target = roomGuide.activePlanTarget {
                    Text("Krok 2/2: Kliknij w AR lub wyceluj w punkt dla: \(target.label)")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.pink)
                        .lineLimit(2)

                    if !capture.liveTagOverlays.isEmpty {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 6) {
                                Text("Wykryte tagi:").font(.caption2).foregroundStyle(.secondary)
                                ForEach(capture.liveTagOverlays) { tag in
                                    Button("Użyj Tag #\(tag.id)") {
                                        if let pt = tag.sessionPoint {
                                            roomGuide.addCalibrationSample(sessionPoint: pt, tagID: tag.id)
                                        } else {
                                            roomGuide.statusNote = "Tag #\(tag.id): brak głębi LiDAR — podejdź bliżej."
                                        }
                                    }
                                    .font(.caption2.bold())
                                    .buttonStyle(.borderedProminent)
                                    .tint(.teal)
                                }
                            }
                        }
                    }

                    HStack(spacing: 8) {
                        Button {
                            let orient = currentInterfaceOrientation()
                            if let pt = capture.sampleCalibrationPoint(
                                normalizedScreenPoint: CGPoint(x: 0.5, y: 0.5),
                                viewportSize: UIScreen.main.bounds.size,
                                orientation: orient) {
                                roomGuide.addCalibrationSample(sessionPoint: pt)
                            } else {
                                roomGuide.statusNote = "Brak głębi LiDAR w krzyżyku — dotknij punkt bezpośrednio na ekranie."
                            }
                        } label: {
                            Label("Zapisz krzyżyk", systemImage: "scope")
                                .font(.caption.weight(.semibold))
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.cyan)

                        Button("← Zmień w 3D") {
                            roomGuide.viewMode = .room3D
                        }
                        .font(.caption.weight(.semibold))
                        .buttonStyle(.bordered)
                    }
                } else {
                    Text("Zapisano \(roomGuide.calibrationPairs.count) pkt. Zaznacz kolejny punkt w 3D Room.")
                        .font(.caption2)
                        .foregroundStyle(.cyan)
                    Button {
                        roomGuide.startPickingAnotherPoint()
                    } label: {
                        Label("← Wybierz punkt w 3D Room", systemImage: "cube.transparent")
                            .font(.caption.weight(.bold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.cyan)
                }
            }
        }
        .padding(8)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
    }

    private func handleARTap(at normalized: CGPoint, viewportSize: CGSize, orientation: UIInterfaceOrientation, raycastFallback: SIMD3<Double>?) {
        guard roomGuide.hasGeometry else { return }
        guard roomGuide.isPickingCalibration || !roomGuide.isCalibrated else { return }
        guard roomGuide.activePlanTarget != nil else {
            roomGuide.statusNote = "Najpierw zaznacz punkt w widoku 3D Room, a potem kliknij go tutaj w AR."
            return
        }
        // If user tapped near a live detected AprilTag, prefer that tag's center + ID.
        for tag in capture.liveTagOverlays {
            if let center = capture.projectImagePointToViewport(tag.imageCenterNorm, viewportSize: viewportSize, orientation: orientation) {
                let tapPx = CGPoint(x: normalized.x * viewportSize.width, y: normalized.y * viewportSize.height)
                if hypot(center.x - tapPx.x, center.y - tapPx.y) <= 44, let tagPt = tag.sessionPoint {
                    roomGuide.addCalibrationSample(sessionPoint: tagPt, tagID: tag.id)
                    return
                }
            }
        }
        if let pt = capture.sampleCalibrationPoint(
            normalizedScreenPoint: normalized,
            viewportSize: viewportSize,
            orientation: orientation,
            raycastFallback: raycastFallback
        ) {
            roomGuide.addCalibrationSample(sessionPoint: pt)
        } else {
            roomGuide.statusNote = "Brak odczytu 3D w tym miejscu — dotknij ściany/mebla bliżej (0.2–5 m)."
        }
    }

    private func flagMismatchFromCrosshair() {
        if let ray = capture.currentCameraRay(),
           let hit = roomGuide.computePlanHit(rayOriginSession: ray.origin, rayDirSession: ray.direction) {
            mismatchDraft = MismatchDraft(positionPlan: hit.pointPlan, targetKind: hit.kind, targetID: hit.targetID)
            return
        }
        if let sessPt = capture.sampleCalibrationPoint(),
           let planPt = roomGuide.sessionPointToPlan(sessPt) {
            mismatchDraft = MismatchDraft(positionPlan: planPt, targetKind: "spot", targetID: nil)
            return
        }
        roomGuide.statusNote = "Aim at a calibrated wall/furniture area before flagging."
    }

    private var scanHUD: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("\(capture.activeProfile.name) • \(capture.tracking) • \(capture.frames) saved • \(capture.lidarAvailable ? "LiDAR" : "RGB only")")
                .font(.caption.weight(.semibold))
            Text(capture.active ? capture.guidance : capture.status)
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(2)
            Text("Tags ready: \(capture.baselineReadyTags) (\(capture.activeTagProfile.rawValue))")
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
            if let est = capture.estimatedRemainingTimeText {
                Text("Storage: \(est)")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            if let warning = capture.qualityWarnings.first {
                Text(warning)
                    .font(.caption2)
                    .foregroundStyle(.orange)
                    .lineLimit(1)
            }
            if let nbv = (roomGuide.isCalibrated ? roomGuide.nextBestView : nil) ?? (capture.active ? capture.localNextBestView : nil) {
                HStack(spacing: 6) {
                    Image(systemName: "location.north.line.fill")
                        .foregroundStyle(.cyan)
                    Text("NBV: \(nbv.headline) — \(nbv.reason)")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.cyan)
                        .lineLimit(2)
                }
            }
            if transfer.isSyncing || !transfer.pendingFolders.isEmpty || transfer.isConfigured {
                Text("LAN sync: \(transfer.status)")
                    .font(.caption2)
                    .foregroundStyle(transfer.lastError != nil ? .orange : .secondary)
                    .lineLimit(1)
            }
            if roomGuide.hasGeometry {
                if let note = roomGuide.statusNote {
                    Text(note).font(.caption2).foregroundStyle(roomGuide.isCalibrated ? .mint : .cyan).lineLimit(2)
                }
                if roomGuide.isCalibrated {
                    let s = roomGuide.coverageSummary
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            legendItem("Green \(s.greenPct)%", color: RoomPalette.green, name: "Sufficient")
                            legendItem("Yellow \(s.yellowPct)%", color: RoomPalette.yellow, name: "Weak")
                            legendItem("Red \(s.redPct)%", color: RoomPalette.red, name: "Missing")
                            legendItem("Blue \(s.blueCount)", color: RoomPalette.blue, name: "Current")
                            legendItem("Gray \(s.grayCount)", color: RoomPalette.gray, name: "Unknown")
                        }
                    }
                    HStack(spacing: 6) {
                        Button("Snap Walls") { roomGuide.snapToWallsAndFurniture() }
                            .font(.caption2.weight(.semibold))
                            .buttonStyle(.bordered)
                        Button("+ Punkt 3D→AR") { roomGuide.startPickingAnotherPoint() }
                            .font(.caption2.weight(.semibold))
                            .buttonStyle(.bordered)
                        Button("Reset") { roomGuide.clearCalibration() }
                            .font(.caption2)
                            .buttonStyle(.bordered)
                    }
                }
            } else if capture.lidarAvailable {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 10) {
                        legendItem("Green \(capture.coveragePreview.stats.greenCount)", color: CoveragePalette.green, name: "Sufficient")
                        legendItem("Yellow \(capture.coveragePreview.stats.yellowCount)", color: CoveragePalette.amber, name: "Weak")
                        legendItem("Blue \(capture.coveragePreview.stats.blueCount)", color: CoveragePalette.blue, name: "Current")
                        legendItem("Gray \(capture.coveragePreview.stats.grayCount)", color: CoveragePalette.gray, name: "Unknown")
                    }
                }
                Text(capture.coveragePreview.capped ? "Guide limit reached • No mark: unknown" : "Gray: unclassified frontier • Red: missing expected geometry")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func legendItem(_ label: String, color: UIColor, name: String) -> some View {
        Label(label, systemImage: "square.fill")
            .font(.caption)
            .foregroundStyle(.primary)
            .labelStyle(LegendStyle(color: Color(uiColor: color)))
            .accessibilityLabel("\(name): \(label)")
    }

    private var actionBar: some View {
        HStack(spacing: 8) {
            Button {
                if capture.active {
                    capture.pauseForCompletionReview()
                    completionReport = capture.buildCompletionReport(
                        roomCoverage: roomGuide.isCalibrated ? roomGuide.coverageSummary : nil
                    )
                } else {
                    capture.start(label: label, preserveWorldTracking: roomGuide.isCalibrated)
                }
            } label: {
                Text(capture.active ? "Review & Finish" : capture.finishing ? "Saving…" : "Start room scan")
                    .lineLimit(1).minimumScaleFactor(0.65)
                    .frame(maxWidth: .infinity, minHeight: 34)
            }
            .buttonStyle(.borderedProminent)
            .disabled(capture.finishing || !capture.supported)
            Button { showRoomPicker = true } label: {
                Image(systemName: roomGuide.hasGeometry ? "cube.fill" : "cube")
                    .frame(width: 44, height: 44)
                    .foregroundStyle(roomGuide.isCalibrated ? .green : (roomGuide.hasGeometry ? .cyan : .primary))
            }
            .accessibilityLabel("Load Studio 3D Room Geometry")
            Button { showOptions = true } label: {
                Image(systemName: "slider.horizontal.3").frame(width: 44, height: 44)
            }
            .accessibilityLabel("Scan options")
            Button { showTransfer = true } label: {
                Image(systemName: "desktopcomputer.and.arrow.down").frame(width: 44, height: 44)
            }
            .accessibilityLabel("Transfer to Mac")
            .disabled(capture.active || capture.finishing)
        }
        .font(.headline)
    }

    private var options: some View {
        CaptureSettingsView(capture: capture, label: $label)
    }
}

private struct CaptureCompletionReviewSheet: View {
    let report: CaptureCompletionReport
    let onResume: () -> Void
    let onFinalize: () -> Void

    var body: some View {
        NavigationStack {
            List {
                Section("Coverage & Overlap") {
                    LabeledContent("Observed coverage", value: report.observedCoverageSummaryText)
                    if let exp = report.expectedCoveragePct {
                        LabeledContent("Expected coverage", value: "\(exp)% green (\(report.expectedMissingPatches)/\(report.expectedTotalPatches) missing)")
                    } else {
                        LabeledContent("Expected coverage", value: "No reference / RoomPlan guide loaded")
                    }
                    LabeledContent("Estimated overlap", value: "\(report.estimatedOverlapPct)%")
                }

                Section("AprilTags & Tracking") {
                    LabeledContent("Ready markers", value: report.readyMarkersCount > 0 ? "\(report.readyMarkersCount) (\(report.readyMarkerIDs.map { "#\($0)" }.joined(separator: ", ")))" : "0")
                    LabeledContent("Weak marker observations", value: report.weakMarkerIDs.isEmpty ? "None" : report.weakMarkerIDs.map { "#\($0)" }.joined(separator: ", "))
                    LabeledContent("Tracking interruptions", value: report.lastTrackingInterruption.map { "\(report.trackingInterruptionsCount) (\($0))" } ?? "\(report.trackingInterruptionsCount)")
                }

                if !report.missingSurfaceRegions.isEmpty {
                    Section("Missing / Weak Surface Regions") {
                        ForEach(report.missingSurfaceRegions) { region in
                            HStack {
                                Text(region.targetKey).font(.caption)
                                Spacer()
                                Text("\(region.missingPatchCount) patch(es)").font(.caption.monospacedDigit()).foregroundStyle(.red)
                            }
                        }
                    }
                }

                Section("Storage & Quality Summary") {
                    LabeledContent("Session storage used", value: String(format: "%.1f MiB", report.sessionStorageMiB))
                    if let free = report.availableStorageMiB {
                        LabeledContent("Device free space", value: "\(free) MiB")
                    }
                    Text(report.qualitySummaryText)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Section {
                    Button {
                        onResume()
                    } label: {
                        Label("Resume Scanning (Keep All Data)", systemImage: "play.circle.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.cyan)

                    Button(role: report.hasRecommendedGaps ? .destructive : .none) {
                        onFinalize()
                    } label: {
                        Label("Finalize & Save Scan", systemImage: "checkmark.circle.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
            .navigationTitle("Completion Review")
            .navigationBarTitleDisplayMode(.inline)
            .interactiveDismissDisabled()
        }
    }
}

private struct LegendStyle: LabelStyle {
    let color: Color

    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 4) {
            configuration.icon.foregroundStyle(color)
            configuration.title
        }
    }
}
