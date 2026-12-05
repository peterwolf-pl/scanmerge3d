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
    private var lastSavedURL: URL?
    private var lastSessionID: UUID?
    let controller = MultiRoomController()

    init() {
        phase = MultiRoomController.isSupported ? .idle : .unsupported
        controller.onCounts = { [weak self] c in self?.counts = c }
        controller.onRoomCaptured = { [weak self] room in
            guard let self else { return }
            self.rooms.append(room)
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
        phase = MultiRoomController.isSupported ? .idle : .unsupported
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
            let localURL = dir.appendingPathComponent("\(safeSlug)-\(sessionID.uuidString.prefix(8)).roomplan.json")
            try jsonData.write(to: localURL, options: .atomic)
            lastSavedURL = localURL
            lastSessionID = sessionID

            if transfer.isConfigured {
                let remoteFile = try await transfer.sendRoomPlan(sessionID: sessionID, label: label, jsonData: jsonData)
                phase = .saved("Synced to Mac: \(remoteFile)")
            } else {
                phase = .saved("Saved locally: \(localURL.lastPathComponent)")
            }
        } catch {
            phase = .failed(error.localizedDescription)
        }
    }

    func retryLastSync(transfer: AutoTransferManager) async {
        guard let url = lastSavedURL, let id = lastSessionID else {
            await saveAndSync(transfer: transfer)
            return
        }
        phase = .saving
        do {
            let data = try Data(contentsOf: url)
            let remoteFile = try await transfer.sendRoomPlan(sessionID: id, label: label, jsonData: data)
            phase = .saved("Synced to Mac: \(remoteFile)")
        } catch {
            phase = .failed(error.localizedDescription)
        }
    }
}

struct RoomPlanCaptureView: View {
    @ObservedObject var model: RoomPlanSessionModel
    @ObservedObject var transfer: AutoTransferManager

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
            HStack(spacing: 8) {
                Button("Reset") { model.reset() }
                    .buttonStyle(.bordered)
                    .frame(minHeight: 38)
                Button("Add Next Room") { model.scanNextRoom() }
                    .buttonStyle(.bordered)
                    .frame(maxWidth: .infinity, minHeight: 38)
                Button("Save & Sync Plan") { Task { await model.saveAndSync(transfer: transfer) } }
                    .buttonStyle(.borderedProminent)
                    .frame(maxWidth: .infinity, minHeight: 38)
            }
        case .saving:
            ProgressView("Merging & syncing floor plan...")
                .frame(maxWidth: .infinity, minHeight: 38)
        case .saved(let msg):
            HStack {
                Text(msg).font(.caption).foregroundStyle(.green)
                Spacer()
                Button("New Plan") { model.reset() }.buttonStyle(.borderedProminent)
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

    var body: some View {
        ContentUnavailableView(
            "RoomPlan unavailable in this SDK",
            systemImage: "square.dashed",
            description: Text("Build on iOS 17+ SDK with RoomPlan framework.")
        )
    }
}
#endif
