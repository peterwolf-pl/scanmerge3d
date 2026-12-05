import AppKit
import Metal
import RealityKit
import SceneKit
import SwiftUI

struct SceneKitPreview: NSViewRepresentable {
    let url: URL?

    func makeNSView(context: Context) -> SCNView {
        let view = SCNView()
        view.allowsCameraControl = true
        view.autoenablesDefaultLighting = true
        view.backgroundColor = NSColor(red: 0.05, green: 0.07, blue: 0.09, alpha: 1.0)
        return view
    }

    func updateNSView(_ view: SCNView, context: Context) {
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
    @Published var photoFolders: [String] = []
    @Published var scenes: [String] = []
    @Published var usdzFiles: [URL] = []
    @Published var selectedModel: URL? = nil
    @Published var selectedPhotoFolder: String = ""
    @Published var detailLevel: String = "full"
    @Published var metalDeviceName: String = MTLCreateSystemDefaultDevice()?.name ?? "Unavailable"
    @Published var objectCaptureSupported: Bool = PhotogrammetrySession.isSupported
    @Published var statusLine: String = "Ready on Apple Silicon"
    @Published var progress: Double = 0
    @Published var isBusy: Bool = false

    func refreshWorkspace() {
        let fm = FileManager.default
        let root = URL(fileURLWithPath: workspacePath, isDirectory: true)
        captures = (try? fm.contentsOfDirectory(atPath: root.appendingPathComponent("captures").path))?
            .filter { $0.hasSuffix(".scanmerge") && !$0.hasPrefix(".") }.sorted() ?? []
        photoFolders = (try? fm.contentsOfDirectory(atPath: root.appendingPathComponent("photos").path))?
            .filter { !$0.hasPrefix(".") }.sorted() ?? []
        if selectedPhotoFolder.isEmpty, let first = photoFolders.first {
            selectedPhotoFolder = first
        }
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
        if let e = fm.enumerator(at: resRoot, includingPropertiesForKeys: nil) {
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

    func runNativeObjectCapture() {
        guard !isBusy, !selectedPhotoFolder.isEmpty else { return }
        let inputURL = URL(fileURLWithPath: workspacePath).appendingPathComponent("photos/\(selectedPhotoFolder)")
        let outDir = URL(fileURLWithPath: workspacePath).appendingPathComponent("results/mac-\(UUID().uuidString.prefix(8))")
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let outUSDZ = outDir.appendingPathComponent("model.usdz")

        isBusy = true
        progress = 0
        statusLine = "Running native Object Capture (\(detailLevel))..."

        Task.detached { [detailLevel] in
            do {
                var cfg = PhotogrammetrySession.Configuration()
                cfg.featureSensitivity = .high
                cfg.sampleOrdering = .unordered
                let session = try PhotogrammetrySession(input: inputURL, configuration: cfg)
                let reqDetail: PhotogrammetrySession.Request.Detail
                switch detailLevel {
                case "preview": reqDetail = .preview
                case "medium": reqDetail = .medium
                case "raw": reqDetail = .raw
                default: reqDetail = .full
                }
                let req = PhotogrammetrySession.Request.modelFile(url: outUSDZ, detail: reqDetail, geometry: nil)
                try session.process(requests: [req])
                for try await update in session.outputs {
                    switch update {
                    case .requestProgress(_, let frac):
                        await MainActor.run { self.progress = frac }
                    case .requestComplete(_, _):
                        await MainActor.run {
                            self.statusLine = "Saved USDZ: \(outUSDZ.lastPathComponent)"
                            self.selectedModel = outUSDZ
                            self.refreshWorkspace()
                        }
                    case .requestError(_, let err):
                        throw err
                    default:
                        break
                    }
                }
                await MainActor.run { self.isBusy = false }
            } catch {
                await MainActor.run {
                    self.statusLine = "Object Capture error: \(error.localizedDescription)"
                    self.isBusy = false
                }
            }
        }
    }
}

struct ContentView: View {
    @StateObject private var model = MacStudioModel()

    var body: some View {
        NavigationSplitView {
            List {
                Section("Apple Silicon Hardware") {
                    LabeledContent("Metal GPU", value: model.metalDeviceName)
                    LabeledContent("Object Capture", value: model.objectCaptureSupported ? "Supported" : "Unavailable")
                }
                Section("Workspace") {
                    Text(model.workspacePath).font(.caption).lineLimit(2)
                    Button("Choose Folder...") { model.chooseWorkspace() }
                    Button("Refresh") { model.refreshWorkspace() }
                    Button("Open Web Studio (127.0.0.1:8765)") { model.openWebStudio() }
                }
                Section("Captures (\(model.captures.count))") {
                    ForEach(model.captures, id: \.self) { Text($0).font(.caption) }
                }
                Section("Scenes (\(model.scenes.count))") {
                    ForEach(model.scenes, id: \.self) { Text($0).font(.caption) }
                }
            }
            .frame(minWidth: 260)
        } detail: {
            VStack(spacing: 12) {
                HStack {
                    Picker("Photos folder", selection: $model.selectedPhotoFolder) {
                        ForEach(model.photoFolders, id: \.self) { Text($0).tag($0) }
                    }
                    .frame(maxWidth: 240)
                    Picker("Detail", selection: $model.detailLevel) {
                        Text("Preview").tag("preview")
                        Text("Medium").tag("medium")
                        Text("Full").tag("full")
                        Text("Raw").tag("raw")
                    }
                    .frame(maxWidth: 160)
                    Button("Run Object Capture") { model.runNativeObjectCapture() }
                        .disabled(model.isBusy || model.selectedPhotoFolder.isEmpty || !model.objectCaptureSupported)
                }
                HStack {
                    Picker("3D USDZ Preview", selection: $model.selectedModel) {
                        ForEach(model.usdzFiles, id: \.self) { url in
                            Text(url.deletingLastPathComponent().lastPathComponent + "/" + url.lastPathComponent).tag(Optional(url))
                        }
                    }
                    if model.isBusy {
                        ProgressView(value: model.progress).frame(width: 160)
                    }
                    Spacer()
                    Text(model.statusLine).font(.caption).foregroundStyle(.secondary)
                }
                SceneKitPreview(url: model.selectedModel)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
            }
            .padding()
        }
        .onAppear { model.refreshWorkspace() }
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
