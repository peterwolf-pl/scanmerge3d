import AppKit
import CoreImage.CIFilterBuiltins
import Metal
import RealityKit
import SceneKit
import SwiftUI

struct SceneKitPreview: NSViewRepresentable {
    let url: URL?

    final class Coordinator { var url: URL? }
    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> SCNView {
        let view = SCNView()
        view.allowsCameraControl = true
        view.autoenablesDefaultLighting = true
        view.backgroundColor = NSColor(red: 0.05, green: 0.07, blue: 0.09, alpha: 1.0)
        return view
    }

    func updateNSView(_ view: SCNView, context: Context) {
        guard context.coordinator.url != url else { return }
        context.coordinator.url = url
        guard let url else {
            view.scene = nil
            return
        }
        view.scene = try? SCNScene(url: url, options: [.checkConsistency: false])
    }
}

@MainActor
final class MacStudioModel: ObservableObject {
    @Published var workspacePath: String = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("ScanMergeWorkspace").path
    @Published var captures: [String] = []
    @Published var scenes: [String] = []
    @Published var usdzFiles: [URL] = []
    @Published var selectedModel: URL? = nil
    @Published var metalDeviceName: String = MTLCreateSystemDefaultDevice()?.name ?? "Unavailable"
    @Published var objectCaptureSupported: Bool = PhotogrammetrySession.isSupported
    @Published var statusLine: String = "Ready on Apple Silicon"
    @Published var studioRunning: Bool = false
    @Published var transferRunning: Bool = false
    @Published var lanEndpoint: String = ""
    @Published var fallbackEndpoint: String = ""
    @Published var transferToken: String = ""
    @Published var caCertPath: String = ""
    @Published var showPairingSheet: Bool = false
    @Published var pairingUseIP: Bool = false

    private var monitorTask: Task<Void, Never>?
    private var ownedStudioProcess: Process?
    private var ownedTransferProcess: Process?
    private let ciContext = CIContext()

    private struct TransferMeta: Decodable {
        let port: Int?
        let endpoint: String?
        let fallback_endpoint: String?
        let ca_cer: String?
    }

    func startBackgroundMonitoring() {
        refreshWorkspace()
        guard monitorTask == nil else { return }
        monitorTask = Task { [weak self] in
            guard let self else { return }
            await self.ensureBackendServices()
            while !Task.isCancelled {
                await self.pollServiceHealth()
                await MainActor.run { self.refreshWorkspace() }
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    func repoRootURL() -> URL? {
        let fm = FileManager.default
        var candidate = Bundle.main.bundleURL
        for _ in 0..<8 {
            if fm.fileExists(atPath: candidate.appendingPathComponent(".venv/bin/python").path) &&
               fm.fileExists(atPath: candidate.appendingPathComponent("src/scanmerge3d/studio.py").path) {
                return candidate
            }
            candidate = candidate.deletingLastPathComponent()
        }
        let fallback = fm.homeDirectoryForCurrentUser.appendingPathComponent("Documents/scanmerge3d/scanmerge3d")
        if fm.fileExists(atPath: fallback.appendingPathComponent(".venv/bin/python").path) {
            return fallback
        }
        return nil
    }

    private func isLocalHTTPAlive(port: Int) async -> Bool {
        guard let url = URL(string: "http://127.0.0.1:\(port)/api/capabilities") else { return false }
        var req = URLRequest(url: url)
        req.timeoutInterval = 0.8
        return (try? await URLSession.shared.data(for: req)) != nil
    }

    private func isLocalPortOpen(host: String = "127.0.0.1", port: UInt16) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var tv = timeval(tv_sec: 0, tv_usec: 300_000)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        inet_pton(AF_INET, host, &addr.sin_addr)
        let res = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        return res == 0
    }

    private func ensureBackendServices() async {
        guard let repo = repoRootURL() else {
            await pollServiceHealth()
            return
        }
        let py = repo.appendingPathComponent(".venv/bin/python").path
        if !(await isLocalHTTPAlive(port: 8765)) && ownedStudioProcess == nil {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: py)
            p.arguments = ["-m", "scanmerge3d.studio", workspacePath]
            p.currentDirectoryURL = repo
            p.standardOutput = FileHandle.nullDevice
            p.standardError = FileHandle.nullDevice
            try? p.run()
            ownedStudioProcess = p
        }
        if !isLocalPortOpen(port: 8766) && ownedTransferProcess == nil {
            launchTransferProcess(repo: repo, pythonPath: py)
        }
        try? await Task.sleep(for: .milliseconds(800))
        await pollServiceHealth()
    }

    private func launchTransferProcess(repo: URL, pythonPath: String) {
        let stateDir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".scanmerge3d")
        try? FileManager.default.createDirectory(at: stateDir, withIntermediateDirectories: true)
        let logURL = stateDir.appendingPathComponent("transfer.log")
        if !FileManager.default.fileExists(atPath: logURL.path) {
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: pythonPath)
        p.arguments = ["-m", "scanmerge3d.transfer", workspacePath, "--host", "0.0.0.0", "--port", "8766", "--auto-tls"]
        p.currentDirectoryURL = repo
        if let fh = try? FileHandle(forWritingTo: logURL) {
            _ = try? fh.seekToEnd()
            p.standardOutput = fh
            p.standardError = fh
        }
        try? p.run()
        ownedTransferProcess = p
    }

    func restartTransferReceiver() {
        guard let repo = repoRootURL() else { return }
        if let proc = ownedTransferProcess, proc.isRunning {
            proc.terminate()
            ownedTransferProcess = nil
        }
        let py = repo.appendingPathComponent(".venv/bin/python").path
        if !isLocalPortOpen(port: 8766) {
            launchTransferProcess(repo: repo, pythonPath: py)
        }
        Task {
            try? await Task.sleep(for: .milliseconds(700))
            await pollServiceHealth()
        }
    }

    private func pollServiceHealth() async {
        let studioUp = await isLocalHTTPAlive(port: 8765)
        let transferUp = isLocalPortOpen(port: 8766)
        let stateDir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".scanmerge3d")
        let metaURL = stateDir.appendingPathComponent("transfer.json")
        let tokenURL = stateDir.appendingPathComponent("transfer.token")
        let defaultCertURL = stateDir.appendingPathComponent("ScanMerge3D-Local-CA.cer")
        let meta = (try? Data(contentsOf: metaURL)).flatMap { try? JSONDecoder().decode(TransferMeta.self, from: $0) }
        let token = (try? String(contentsOf: tokenURL, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        await MainActor.run {
            self.studioRunning = studioUp
            self.transferRunning = transferUp
            self.lanEndpoint = meta?.endpoint ?? ""
            self.fallbackEndpoint = meta?.fallback_endpoint ?? ""
            self.transferToken = token
            self.caCertPath = meta?.ca_cer ?? (FileManager.default.fileExists(atPath: defaultCertURL.path) ? defaultCertURL.path : "")
        }
    }

    func pairingURLString(useFallbackIP: Bool = false) -> String? {
        let target = useFallbackIP && !fallbackEndpoint.isEmpty ? fallbackEndpoint : lanEndpoint
        guard !target.isEmpty, transferToken.count >= 32 else { return nil }
        var items = [
            URLQueryItem(name: "url", value: target),
            URLQueryItem(name: "token", value: transferToken),
        ]
        if !caCertPath.isEmpty, let caData = try? Data(contentsOf: URL(fileURLWithPath: caCertPath)) {
            let b64url = caData.base64EncodedString()
                .replacingOccurrences(of: "+", with: "-")
                .replacingOccurrences(of: "/", with: "_")
                .replacingOccurrences(of: "=", with: "")
            items.append(URLQueryItem(name: "ca", value: b64url))
        }
        var comps = URLComponents()
        comps.scheme = "scanmerge3d"
        comps.host = "pair"
        comps.queryItems = items
        return comps.string
    }

    func makeQRCodeImage(from text: String) -> NSImage? {
        let filter = CIFilter.qrCodeGenerator()
        filter.message = Data(text.utf8)
        filter.correctionLevel = "M"
        guard let output = filter.outputImage else { return nil }
        let scaled = output.transformed(by: CGAffineTransform(scaleX: 10, y: 10))
        guard let cgImage = ciContext.createCGImage(scaled, from: scaled.extent) else { return nil }
        return NSImage(cgImage: cgImage, size: NSSize(width: 280, height: 280))
    }

    func copyToPasteboard(_ value: String, label: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(value, forType: .string)
        statusLine = "Copied \(label)"
    }

    func revealCACertificate() {
        guard !caCertPath.isEmpty else { return }
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: caCertPath)])
    }

    func airDropCACertificate() {
        guard !caCertPath.isEmpty else { return }
        let url = URL(fileURLWithPath: caCertPath)
        if let service = NSSharingService(named: .sendViaAirDrop), service.canPerform(withItems: [url]) {
            service.perform(withItems: [url])
        } else {
            revealCACertificate()
        }
    }

    func refreshWorkspace() {
        let fm = FileManager.default
        let root = URL(fileURLWithPath: workspacePath, isDirectory: true)
        captures = (try? fm.contentsOfDirectory(atPath: root.appendingPathComponent("captures").path))?
            .filter { $0.hasSuffix(".scanmerge") && !$0.hasPrefix(".") }.sorted() ?? []
        scenes = (try? fm.contentsOfDirectory(atPath: root.appendingPathComponent("scenes").path))?
            .filter { !$0.hasPrefix(".") }.sorted() ?? []

        var models: [URL] = []
        let objRoot = root.appendingPathComponent("objects")
        if let e = fm.enumerator(at: objRoot, includingPropertiesForKeys: nil) {
            for case let u as URL in e where u.pathExtension.lowercased() == "usdz" {
                models.append(u)
            }
        }
        let resRoot = root.appendingPathComponent("results")
        if let e = fm.enumerator(at: resRoot, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
            for case let u as URL in e where u.pathExtension.lowercased() == "usdz" {
                models.append(u)
            }
        }
        usdzFiles = models.sorted { $0.path < $1.path }
        if selectedModel == nil { selectedModel = usdzFiles.first }
    }

    func chooseWorkspace() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            workspacePath = url.path
            refreshWorkspace()
        }
    }

    func openWebStudio() {
        if let url = URL(string: "http://127.0.0.1:8765/") {
            NSWorkspace.shared.open(url)
        }
    }


}

struct ContentView: View {
    @StateObject private var model = MacStudioModel()
    @StateObject private var backend = StudioBackendClient()
    @StateObject private var inspector = SceneInspectorModel()
    @StateObject private var objects = ObjectStudioModel()
    @StateObject private var mergeModel = MergeCapturesModel()
    @StateObject private var reconstructModel = ReconstructionModel()
    @StateObject private var floorPlanModel = FloorPlanViewModel()
    @State private var selectedSection: StudioSection? = .reconstruction

    var body: some View {
        NavigationSplitView {
            List(selection: $selectedSection) {
                Section("Workspace & Data") {
                    NavigationLink(value: StudioSection.projects) { Label("Projects", systemImage: "folder") }
                    NavigationLink(value: StudioSection.captures) { Label("Captures (\(model.captures.count))", systemImage: "camera.viewfinder") }
                    NavigationLink(value: StudioSection.aprilTagNetwork) { Label("AprilTag network", systemImage: "point.3.connected.trianglepath.dotted") }
                    NavigationLink(value: StudioSection.floorPlans) { Label("Floor plans", systemImage: "map") }
                }
                Section("Reconstruction Pipeline") {
                    NavigationLink(value: StudioSection.registration) { Label("Registration", systemImage: "link") }
                    NavigationLink(value: StudioSection.reconstruction) { Label("Reconstruction", systemImage: "cube.transparent") }
                    NavigationLink(value: StudioSection.objects) { Label("Objects", systemImage: "shippingbox") }
                    NavigationLink(value: StudioSection.textures) { Label("Textures", systemImage: "photo.on.rectangle") }
                    NavigationLink(value: StudioSection.sceneComposition) { Label("Scene composition", systemImage: "square.stack.3d.up") }
                }
                Section("Inspection & Quality") {
                    NavigationLink(value: StudioSection.inspector3D) { Label("3D Inspector", systemImage: "view.3d") }
                    NavigationLink(value: StudioSection.measurements) { Label("Measurements", systemImage: "ruler") }
                    NavigationLink(value: StudioSection.diagnostics) { Label("Diagnostics", systemImage: "waveform.path.ecg") }
                }
                Section("Output & System") {
                    NavigationLink(value: StudioSection.exports) { Label("Exports", systemImage: "square.and.arrow.up") }
                    NavigationLink(value: StudioSection.settings) { Label("Settings", systemImage: "gearshape") }
                }
                Section("Hardware Status") {
                    LabeledContent("Metal GPU", value: model.metalDeviceName).font(.caption2)
                    LabeledContent("Studio", value: model.studioRunning ? "Active :8765" : "Offline").font(.caption2)
                    LabeledContent("LAN :8766", value: model.transferRunning ? "Active" : "Offline").font(.caption2)
                }
            }
            .frame(minWidth: 250)
        } detail: {
            VStack(spacing: 0) {
                if let activeJob = backend.jobs.first(where: { $0.state == "running" || $0.state == "queued" }) {
                    ActiveJobBanner(job: activeJob, client: backend)
                    Divider()
                }
                Group {
                    switch selectedSection ?? .reconstruction {
                    case .projects:
                        ProjectsSectionView(mac: model, client: backend)
                    case .captures:
                        CapturesSectionView(client: backend)
                    case .aprilTagNetwork:
                        AprilTagNetworkSectionView(client: backend)
                    case .floorPlans:
                        FloorPlanView(model: floorPlanModel)
                    case .registration:
                        MergeCapturesView(model: mergeModel)
                    case .reconstruction:
                        ReconstructionView(model: reconstructModel, workspaceCaptures: model.captures, workspaceScenes: model.scenes)
                    case .objects:
                        objectCaptureDetail
                    case .textures:
                        TexturesAndCompositionSectionView(title: "Textures & Block UV Atlases", client: backend, mac: model)
                    case .sceneComposition:
                        TexturesAndCompositionSectionView(title: "Scene Composition", client: backend, mac: model)
                    case .measurements:
                        MeasurementsWorkspaceView(client: backend)
                    case .inspector3D:
                        SceneInspectionView(inspector: inspector, client: backend, workspacePath: model.workspacePath, captures: model.captures, usdzFiles: model.usdzFiles)
                    case .diagnostics:
                        DiagnosticsAndJobsView(client: backend)
                    case .exports:
                        ExportsSectionView(mac: model)
                    case .settings:
                        SettingsSectionView(mac: model, client: backend)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .onAppear { model.startBackgroundMonitoring() }
        .task {
            while !Task.isCancelled {
                await backend.refreshJobsOnly()
                let hasActive = backend.jobs.contains { $0.state == "running" || $0.state == "queued" }
                try? await Task.sleep(for: .milliseconds(hasActive ? 1200 : 3500))
            }
        }
        .sheet(isPresented: $model.showPairingSheet) {
            PairingSheet(model: model)
        }
    }

    private var objectCaptureDetail: some View {
        VStack(spacing: 12) {
            ObjectStudioControls(objects: objects, mac: model)
            HStack {
                Picker("3D USDZ Preview", selection: $model.selectedModel) {
                    ForEach(Array(Set(model.usdzFiles + [model.selectedModel].compactMap { $0 })).sorted { $0.path < $1.path }, id: \.self) { url in
                        Text(url.deletingLastPathComponent().lastPathComponent + "/" + url.lastPathComponent).tag(Optional(url))
                    }
                }
                Spacer()
                Button("Open USDZ") { if let url = model.selectedModel { NSWorkspace.shared.open(url) } }
                    .disabled(model.selectedModel == nil)
            }
            SceneKitPreview(url: model.selectedModel)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .clipShape(RoundedRectangle(cornerRadius: 8))
        }
    }
}

private struct ActiveJobBanner: View {
    let job: PersistedJob
    @ObservedObject var client: StudioBackendClient

    var body: some View {
        let pct = max(0, min(100, Int(((job.progress ?? 0.0) * 100.0).rounded())))
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text((job.kind ?? "job").uppercased())
                        .font(.caption.bold())
                    if let sc = job.scene_name, !sc.isEmpty {
                        Text("· \(sc)").font(.caption.weight(.semibold))
                    }
                    Text("[\(String(job.id.prefix(8)))]")
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                    Text("\(pct)%")
                        .font(.caption.monospacedDigit().bold())
                        .foregroundStyle(.cyan)
                }
                Text(job.stage)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            ProgressView(value: min(max(job.progress ?? 0.0, 0.0), 1.0))
                .progressViewStyle(.linear)
                .frame(minWidth: 160, maxWidth: 320)
            if job.kind == "reconstruct" {
                Button("Pause") { Task { await client.pauseJob(job.id) } }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
            Button("Cancel") { Task { await client.cancelJob(job.id) } }
                .buttonStyle(.bordered)
                .controlSize(.small)
            Button("Kill", role: .destructive) { Task { await client.killJob(job.id) } }
                .buttonStyle(.borderedProminent)
                .tint(.red)
                .controlSize(.small)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(Color(nsColor: .controlBackgroundColor))
    }
}

struct PairingSheet: View {
    @ObservedObject var model: MacStudioModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(spacing: 14) {
            Text("Pair iPhone for Auto-Transfer").font(.headline)
            Picker("Address", selection: $model.pairingUseIP) {
                Text(model.lanEndpoint).tag(false)
                if !model.fallbackEndpoint.isEmpty {
                    Text(model.fallbackEndpoint).tag(true)
                }
            }
            .pickerStyle(.segmented)
            if let pairURL = model.pairingURLString(useFallbackIP: model.pairingUseIP),
               let qr = model.makeQRCodeImage(from: pairURL) {
                Image(nsImage: qr)
                    .interpolation(.none)
                    .resizable()
                    .scaledToFit()
                    .frame(width: 280, height: 280)
                    .padding(14)
                    .background(Color.white)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                Text("Scan this QR code with the iPhone Camera app to pair endpoint, token, and pinned Mac CA automatically.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            HStack {
                Button("Copy URL") {
                    model.copyToPasteboard(model.pairingUseIP && !model.fallbackEndpoint.isEmpty ? model.fallbackEndpoint : model.lanEndpoint, label: "LAN URL")
                }
                Button("Copy Token") {
                    model.copyToPasteboard(model.transferToken, label: "pairing token")
                }
                Button("AirDrop CA Cert") { model.airDropCACertificate() }
                Button("Close") { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(24)
        .frame(width: 460)
    }
}

@main
struct ScanMergeMacApp: App {
    var body: some SwiftUI.Scene {
        WindowGroup("ScanMerge3D Studio") {
            ContentView()
                .frame(minWidth: 960, minHeight: 640)
        }
    }
}
