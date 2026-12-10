import SwiftUI
import UIKit

#if canImport(RoomPlan)
import ARKit
import RoomPlan

@MainActor
final class MultiRoomController: UIViewController, RoomCaptureViewDelegate, RoomCaptureSessionDelegate {
    struct Counts: Equatable {
        var walls = 0, doors = 0, windows = 0, objects = 0
    }

    var onCounts: ((Counts) -> Void)?
    var onRoomCaptured: ((CapturedRoom) -> Void)?
    var onFailure: ((String) -> Void)?

    // Shared ARSession keeps all sequentially scanned rooms in one coordinate frame.
    private let arSession = ARSession()
    private lazy var captureView = RoomCaptureView(frame: .zero, arSession: arSession)
    private var running = false

    static var isSupported: Bool { RoomCaptureSession.isSupported }

    override func viewDidLoad() {
        super.viewDidLoad()
        captureView.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(captureView)
        NSLayoutConstraint.activate([
            captureView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            captureView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            captureView.topAnchor.constraint(equalTo: view.topAnchor),
            captureView.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
        captureView.delegate = self
        captureView.captureSession.delegate = self
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        stopAll()
    }

    func startRoom() {
        guard Self.isSupported else { return }
        var config = RoomCaptureSession.Configuration()
        config.isCoachingEnabled = true
        running = true
        captureView.captureSession.run(configuration: config)
    }

    func finishRoom() {
        guard running else { return }
        captureView.captureSession.stop(pauseARSession: false)
    }

    func stopAll() {
        guard running else { return }
        running = false
        captureView.captureSession.stop(pauseARSession: true)
    }

    nonisolated func captureSession(_ session: RoomCaptureSession, didUpdate room: CapturedRoom) {
        let counts = Counts(
            walls: room.walls.count,
            doors: room.doors.count,
            windows: room.windows.count,
            objects: room.objects.count
        )
        Task { @MainActor in self.onCounts?(counts) }
    }

    nonisolated func captureSession(_ session: RoomCaptureSession, didEndWith data: CapturedRoomData, error: Error?) {
        if let error {
            Task { @MainActor in self.onFailure?(error.localizedDescription) }
        }
    }

    nonisolated func captureView(shouldPresent roomDataForProcessing: CapturedRoomData, error: Error?) -> Bool {
        true
    }

    nonisolated func captureView(didPresent processedResult: CapturedRoom, error: Error?) {
        Task { @MainActor in
            if let error {
                self.onFailure?(error.localizedDescription)
            } else {
                self.onRoomCaptured?(processedResult)
            }
        }
    }
}

private struct RoomCaptureContainer: UIViewControllerRepresentable {
    let controller: MultiRoomController

    func makeUIViewController(context: Context) -> MultiRoomController { controller }
    func updateUIViewController(_ uiViewController: MultiRoomController, context: Context) {}
}

@MainActor
final class RoomPlanSessionModel: ObservableObject {
    enum Phase: Equatable {
        case unsupported, idle, scanning, processing, reviewing, saving
        case saved(String)
        case failed(String)
    }

    @Published private(set) var phase: Phase
    @Published private(set) var rooms: [CapturedRoom] = []
    @Published private(set) var counts = MultiRoomController.Counts()
    @Published var label = "Apartment"
    @Published private(set) var generatedGuideModel: RoomGeometryModel?
    private var lastSavedURL: URL?
    private var lastSessionID: UUID?
    let controller = MultiRoomController()

    init() {
        phase = MultiRoomController.isSupported ? .idle : .unsupported
        controller.onCounts = { [weak self] c in self?.counts = c }
        controller.onRoomCaptured = { [weak self] room in
            guard let self else { return }
            self.rooms.append(room)
            self.generatedGuideModel = Self.buildRoomGeometryModel(from: [room], label: self.label)
            self.phase = .reviewing
        }
        controller.onFailure = { [weak self] msg in
            guard let self else { return }
            self.phase = self.rooms.isEmpty ? .failed(msg) : .reviewing
        }
    }

    var active: Bool { phase == .scanning || phase == .processing || phase == .saving }

    func startRoom() {
        guard MultiRoomController.isSupported else {
            phase = .unsupported
            return
        }
        counts = MultiRoomController.Counts()
        phase = .scanning
        controller.startRoom()
    }

    func cancelScanning() {
        guard phase == .scanning else { return }
        controller.stopAll()
        counts = MultiRoomController.Counts()
        phase = rooms.isEmpty ? .idle : .reviewing
    }

    func finishRoom() {
        guard phase == .scanning else { return }
        phase = .processing
        controller.finishRoom()
    }

    func scanNextRoom() {
        guard phase == .reviewing else { return }
        startRoom()
    }

    func reset() {
        controller.stopAll()
        rooms = []
        counts = MultiRoomController.Counts()
        generatedGuideModel = nil
        phase = MultiRoomController.isSupported ? .idle : .unsupported
    }

    /// Converts captured RoomPlan surfaces & furniture into a local `RoomGeometryModel` for immediate expected-surface guidance.
    func refreshGuideGeometry() async -> RoomGeometryModel? {
        guard !rooms.isEmpty else { return nil }
        if rooms.count > 1, let structure = try? await StructureBuilder(options: [.beautifyObjects]).capturedStructure(from: rooms) {
            let model = Self.buildRoomGeometryModel(
                walls: structure.walls,
                doors: structure.doors,
                windows: structure.windows,
                openings: structure.openings,
                objects: structure.objects,
                label: label
            )
            generatedGuideModel = model
            return model
        }
        let model = Self.buildRoomGeometryModel(from: rooms, label: label)
        generatedGuideModel = model
        return model
    }

    static func buildRoomGeometryModel(from rooms: [CapturedRoom], label: String) -> RoomGeometryModel {
        let walls = rooms.flatMap(\.walls)
        let doors = rooms.flatMap(\.doors)
        let windows = rooms.flatMap(\.windows)
        let openings = rooms.flatMap(\.openings)
        let objects = rooms.flatMap(\.objects)
        return buildRoomGeometryModel(walls: walls, doors: doors, windows: windows, openings: openings, objects: objects, label: label)
    }

    private static func buildRoomGeometryModel(
        walls: [CapturedRoom.Surface],
        doors: [CapturedRoom.Surface],
        windows: [CapturedRoom.Surface],
        openings: [CapturedRoom.Surface],
        objects: [CapturedRoom.Object],
        label: String
    ) -> RoomGeometryModel {
        var wallModels: [RoomGeometryModel.Wall] = []
        var wallLookup: [UUID: CapturedRoom.Surface] = [:]
        var minX = Double.infinity, maxX = -Double.infinity
        var minZ = Double.infinity, maxZ = -Double.infinity
        var minY = Double.infinity

        for w in walls {
            wallLookup[w.identifier] = w
            let c = SIMD3<Double>(Double(w.transform.columns.3.x), Double(w.transform.columns.3.y), Double(w.transform.columns.3.z))
            let xAxis = SIMD3<Double>(Double(w.transform.columns.0.x), 0, Double(w.transform.columns.0.z))
            let xNorm = simd_length(xAxis) > 1e-5 ? simd_normalize(xAxis) : SIMD3<Double>(1, 0, 0)
            let halfL = 0.5 * Double(max(0.1, w.dimensions.x))
            let start = c - xNorm * halfL
            let end = c + xNorm * halfL
            let h = Double(max(0.5, w.dimensions.y))
            let thick = Double(max(0.05, w.dimensions.z))
            minY = min(minY, c.y - 0.5 * h)
            minX = min(minX, min(start.x, end.x)); maxX = max(maxX, max(start.x, end.x))
            minZ = min(minZ, min(start.z, end.z)); maxZ = max(maxZ, max(start.z, end.z))
            wallModels.append(RoomGeometryModel.Wall(
                id: w.identifier.uuidString,
                start: [start.x, start.z],
                end: [end.x, end.z],
                thickness: thick,
                height: h,
                story: 0
            ))
        }

        func convertOpenings(_ list: [CapturedRoom.Surface]) -> [RoomGeometryModel.Opening] {
            list.compactMap { op in
                guard let pid = op.parentIdentifier, let parent = wallLookup[pid] else { return nil }
                let pc = SIMD3<Double>(Double(parent.transform.columns.3.x), Double(parent.transform.columns.3.y), Double(parent.transform.columns.3.z))
                let oc = SIMD3<Double>(Double(op.transform.columns.3.x), Double(op.transform.columns.3.y), Double(op.transform.columns.3.z))
                let xAxis = SIMD3<Double>(Double(parent.transform.columns.0.x), 0, Double(parent.transform.columns.0.z))
                let xNorm = simd_length(xAxis) > 1e-5 ? simd_normalize(xAxis) : SIMD3<Double>(1, 0, 0)
                let parentLen = Double(max(0.1, parent.dimensions.x))
                let wallStart = pc - xNorm * (0.5 * parentLen)
                let alongFrac = max(0.0, min(1.0, simd_dot(oc - wallStart, xNorm) / parentLen))
                let sill = max(0.0, (oc.y - 0.5 * Double(op.dimensions.y)) - (pc.y - 0.5 * Double(parent.dimensions.y)))
                return RoomGeometryModel.Opening(
                    id: op.identifier.uuidString,
                    wall_id: pid.uuidString,
                    position: alongFrac,
                    width: Double(max(0.1, op.dimensions.x)),
                    height: Double(max(0.1, op.dimensions.y)),
                    sill_height: sill
                )
            }
        }

        let objModels: [RoomGeometryModel.ObjectBox] = objects.map { obj in
            let c = SIMD3<Double>(Double(obj.transform.columns.3.x), Double(obj.transform.columns.3.y), Double(obj.transform.columns.3.z))
            let yaw = atan2(Double(obj.transform.columns.0.z), Double(obj.transform.columns.0.x))
            let h = Double(max(0.05, obj.dimensions.y))
            let elev = max(0.0, (c.y - 0.5 * h) - (minY.isFinite ? minY : 0.0))
            return RoomGeometryModel.ObjectBox(
                id: obj.identifier.uuidString,
                category: String(describing: obj.category),
                center: [c.x, c.z],
                corners: nil,
                size: [Double(obj.dimensions.x), Double(obj.dimensions.z), h],
                yaw_rad: yaw,
                elevation_m: elev,
                story: 0
            )
        }

        let slug = label.trimmingCharacters(in: .whitespacesAndNewlines)
        let stem = slug.isEmpty ? "roomplan-live" : slug
        let bounds = minX.isFinite ? [minX, minZ, maxX, maxZ] : [-3.0, -3.0, 3.0, 3.0]
        return RoomGeometryModel(
            name: "\(stem).roomplan.json",
            stem: stem,
            kind: "roomplan",
            units: "m",
            coordinate_status: "roomplan_local",
            walls: wallModels,
            doors: convertOpenings(doors),
            windows: convertOpenings(windows),
            openings: convertOpenings(openings),
            objects: objModels,
            bounds: bounds,
            metadata: RoomGeometryModel.Metadata(floor_y_m: minY.isFinite ? minY : 0.0),
            apriltags: nil,
            annotations: []
        )
    }

    func saveAndSync(transfer: AutoTransferManager) async {
        guard !rooms.isEmpty else { return }
        if rooms.allSatisfy({ $0.walls.isEmpty }) {
            phase = .failed("No walls detected in this scan. Scan at least one wall before saving.")
            return
        }
        phase = .saving
        controller.stopAll()
        do {
            let jsonData: Data
            if rooms.count > 1 {
                let structure = try await StructureBuilder(options: [.beautifyObjects]).capturedStructure(from: rooms)
                jsonData = try JSONEncoder().encode(structure)
            } else {
                do {
                    let structure = try await StructureBuilder(options: [.beautifyObjects]).capturedStructure(from: rooms)
                    jsonData = try JSONEncoder().encode(structure)
                } catch {
                    jsonData = try JSONEncoder().encode(rooms[0])
                }
            }
            let sessionID = UUID()
            let docs = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                   appropriateFor: nil, create: true)
            let dir = docs.appendingPathComponent("RoomPlans", isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let slug = label.trimmingCharacters(in: .whitespacesAndNewlines)
            let safeSlug = slug.isEmpty ? "roomplan" : slug.replacingOccurrences(of: "[^A-Za-z0-9._-]+", with: "-", options: .regularExpression)
            let baseSlug = safeSlug.trimmingCharacters(in: CharacterSet(charactersIn: "-."))
            let finalSlug = baseSlug.isEmpty ? "roomplan" : baseSlug
            let localURL = dir.appendingPathComponent("\(finalSlug)-\(sessionID.uuidString.prefix(8)).roomplan.json")
            try jsonData.write(to: localURL, options: .atomic)
            let meta = RoomPlanMetaRecord(
                session_id: sessionID.uuidString.lowercased(),
                label: slug.isEmpty ? "Apartment" : slug,
                walls: counts.walls,
                rooms: rooms.count
            )
            let metaData = try JSONEncoder().encode(meta)
            try metaData.write(to: RoomPlanPackageValidator.metaURL(for: localURL), options: .atomic)
            lastSavedURL = localURL
            lastSessionID = sessionID

            // Always persist to iPhone disk first and enqueue into AutoTransferManager (identical to LiDAR scans).
            transfer.enqueueCompletedSession(at: localURL)
            if transfer.isConfigured && transfer.autoUploadEnabled {
                phase = .saved("Saved on iPhone (\(localURL.lastPathComponent)) — syncing to Mac…")
            } else {
                phase = .saved("Saved on iPhone (\(localURL.lastPathComponent)) — queued for Mac sync")
            }
        } catch {
            phase = .failed(error.localizedDescription)
        }
    }

    func retryLastSync(transfer: AutoTransferManager) async {
        guard let url = lastSavedURL else {
            await saveAndSync(transfer: transfer)
            return
        }
        transfer.syncPendingSessions(forceRoots: [url])
        phase = .saved("Saved on iPhone (\(url.lastPathComponent)) — retrying Mac sync…")
    }
}

struct RoomPlanCaptureView: View {
    @ObservedObject var model: RoomPlanSessionModel
    @ObservedObject var transfer: AutoTransferManager
    var onUseAsGuide: ((RoomGeometryModel) -> Void)? = nil
    var onOpenTransfer: (() -> Void)? = nil

    var body: some View {
        VStack(spacing: 8) {
            if model.phase == .unsupported {
                ContentUnavailableView(
                    "RoomPlan requires LiDAR",
                    systemImage: "lidar.sensor",
                    description: Text("Use Room scan or Object photos on non-LiDAR devices.")
                )
            } else {
                ZStack {
                    RoomCaptureContainer(controller: model.controller)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .clipShape(RoundedRectangle(cornerRadius: 10))
                    if model.phase == .idle {
                        VStack(spacing: 8) {
                            Image(systemName: "square.split.2x2")
                                .font(.largeTitle)
                                .foregroundStyle(.teal)
                            Text("Quick multi-room 2D/3D floor plan")
                                .font(.headline)
                            Text("Tap Start Room Plan, scan walls/doors/windows, then add rooms or sync to Mac.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .multilineTextAlignment(.center)
                                .padding(.horizontal, 24)
                        }
                        .padding()
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                    }
                }
                hudBar
                actionBar
            }
        }
        .padding(8)
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .onDisappear {
            UIApplication.shared.isIdleTimerDisabled = false
            model.cancelScanning()
        }
    }

    private var hudBar: some View {
        HStack {
            TextField("Plan label", text: $model.label)
                .textFieldStyle(.roundedBorder)
                .frame(maxWidth: 160)
                .disabled(model.active)
            Spacer()
            Text("Rooms: \(model.rooms.count) • W:\(model.counts.walls) D:\(model.counts.doors) Win:\(model.counts.windows)")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private var actionBar: some View {
        switch model.phase {
        case .idle:
            Button {
                model.startRoom()
            } label: {
                Text("Start Room Plan")
                    .frame(maxWidth: .infinity, minHeight: 38)
            }
            .buttonStyle(.borderedProminent)
        case .scanning:
            HStack(spacing: 8) {
                Button("Cancel", role: .cancel) { model.cancelScanning() }
                    .buttonStyle(.bordered)
                    .frame(minHeight: 38)
                Button {
                    model.finishRoom()
                } label: {
                    Text("Finish Room")
                        .frame(maxWidth: .infinity, minHeight: 38)
                }
                .buttonStyle(.borderedProminent)
            }
        case .processing:
            ProgressView("Processing room geometry...")
                .frame(maxWidth: .infinity, minHeight: 38)
        case .reviewing:
            VStack(spacing: 6) {
                HStack(spacing: 8) {
                    Button("Reset") { model.reset() }
                        .buttonStyle(.bordered)
                        .frame(minHeight: 36)
                    Button("Add Next Room") { model.scanNextRoom() }
                        .buttonStyle(.bordered)
                        .frame(maxWidth: .infinity, minHeight: 36)
                    Button("Save & Sync") { Task { await model.saveAndSync(transfer: transfer) } }
                        .buttonStyle(.borderedProminent)
                        .frame(maxWidth: .infinity, minHeight: 36)
                }
                if let onUseAsGuide {
                    Button {
                        Task {
                            if let geom = await model.refreshGuideGeometry() {
                                onUseAsGuide(geom)
                            }
                        }
                    } label: {
                        Label("Use as Capture Guide (Red/Yellow/Green/Blue/Gray)", systemImage: "cube.fill")
                            .font(.caption.weight(.semibold))
                            .frame(maxWidth: .infinity, minHeight: 32)
                    }
                    .buttonStyle(.bordered)
                    .tint(.cyan)
                }
            }
        case .saving:
            ProgressView("Merging & syncing floor plan...")
                .frame(maxWidth: .infinity, minHeight: 38)
        case .saved(let msg):
            VStack(spacing: 6) {
                HStack {
                    Text(msg).font(.caption).foregroundStyle(.green)
                    Spacer()
                    if let onOpenTransfer {
                        Button("Queue (\(transfer.pendingFolders.count))") { onOpenTransfer() }
                            .buttonStyle(.bordered)
                    }
                    Button("New Plan") { model.reset() }.buttonStyle(.borderedProminent)
                }
                Text(transfer.status).font(.caption2).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                if let onUseAsGuide {
                    Button {
                        Task {
                            if let geom = await model.refreshGuideGeometry() {
                                onUseAsGuide(geom)
                            }
                        }
                    } label: {
                        Label("Use Saved Plan as Capture Guide", systemImage: "cube.fill")
                            .font(.caption.weight(.semibold))
                            .frame(maxWidth: .infinity, minHeight: 32)
                    }
                    .buttonStyle(.bordered)
                    .tint(.cyan)
                }
            }
        case .failed(let msg):
            HStack {
                Text(msg).font(.caption).foregroundStyle(.orange).lineLimit(2)
                Spacer()
                if !model.rooms.isEmpty {
                    Button("Retry Sync") { Task { await model.retryLastSync(transfer: transfer) } }
                        .buttonStyle(.borderedProminent)
                }
                Button("New Plan") { model.reset() }.buttonStyle(.bordered)
            }
        case .unsupported:
            EmptyView()
        }
    }
}
#else
@MainActor
final class RoomPlanSessionModel: ObservableObject {
    var active: Bool { false }
    func cancelScanning() {}
}

struct RoomPlanCaptureView: View {
    @ObservedObject var model: RoomPlanSessionModel
    @ObservedObject var transfer: AutoTransferManager
    var onUseAsGuide: ((RoomGeometryModel) -> Void)? = nil
    var onOpenTransfer: (() -> Void)? = nil

    var body: some View {
        ContentUnavailableView(
            "RoomPlan unavailable in this SDK",
            systemImage: "square.dashed",
            description: Text("Build on iOS 17+ SDK with RoomPlan framework.")
        )
    }
}
#endif
