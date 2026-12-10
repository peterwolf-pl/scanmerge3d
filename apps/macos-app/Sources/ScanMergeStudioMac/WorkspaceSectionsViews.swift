import AppKit
import SwiftUI
import UniformTypeIdentifiers

enum StudioSection: String, CaseIterable, Identifiable {
    case projects = "Projects"
    case captures = "Captures"
    case aprilTagNetwork = "AprilTag network"
    case floorPlans = "Floor plans"
    case registration = "Registration"
    case reconstruction = "Reconstruction"
    case objects = "Objects"
    case textures = "Textures"
    case sceneComposition = "Scene composition"
    case measurements = "Measurements"
    case inspector3D = "3D Inspector"
    case diagnostics = "Diagnostics"
    case exports = "Exports"
    case settings = "Settings"

    var id: String { rawValue }
}

struct ProjectsSectionView: View {
    @ObservedObject var mac: MacStudioModel
    @ObservedObject var client: StudioBackendClient

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Project Overview").font(.title3.bold())
                GroupBox("Active Workspace") {
                    Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
                        GridRow { Text("Workspace Directory:"); Text(mac.workspacePath).textSelection(.enabled) }
                        GridRow { Text("Captures Count:"); Text("\(mac.captures.count)") }
                        GridRow { Text("Reconstructed Scenes:"); Text("\(mac.scenes.count)") }
                        GridRow { Text("USDZ Objects:"); Text("\(mac.usdzFiles.count)") }
                        GridRow { Text("Studio Server:"); Text(mac.studioRunning ? "Online (:8765)" : "Offline") }
                        GridRow { Text("LAN Transfer:"); Text(mac.transferRunning ? "Online (:8766)" : "Offline") }
                    }
                    .font(.caption)
                    .padding(4)
                }
                HStack {
                    Button("Choose Workspace Folder...") { mac.chooseWorkspace() }
                    Button("Refresh Workspace") {
                        mac.refreshWorkspace()
                        Task { await client.refreshWorkspaceCatalog() }
                    }
                    Button("Open Web Studio (:8765)") { mac.openWebStudio() }
                }
            }
            .padding()
        }
        .task { await client.refreshWorkspaceCatalog() }
    }
}

struct CapturesSectionView: View {
    @ObservedObject var client: StudioBackendClient

    private func pickFoldersAndImport() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK {
            Task { await client.batchImportCaptures(urls: panel.urls) }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Captures & Verified Import").font(.title3.bold())
                Spacer()
                Button("Import Folders...") { pickFoldersAndImport() }
                Button("Scan Watched Dirs") { Task { await client.scanWatchedImportDirs() } }
                Button("Refresh Captures") { Task { await client.refreshWorkspaceCatalog() } }
            }
            Text("Drag & drop .scanmerge capture folders here for SHA-256 verified batch ingestion (duplicates and incomplete captures are detected automatically).")
                .font(.caption)
                .foregroundStyle(.secondary)
            if !client.lastImportReport.isEmpty {
                Text(client.lastImportReport).font(.caption.bold()).foregroundStyle(.green)
            }
            List(client.scans) { scan in
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(scan.label ?? scan.name).font(.headline)
                        Text("(\(scan.name))").font(.caption).foregroundStyle(.secondary)
                        Spacer()
                        Text((scan.state ?? "unknown").uppercased()).font(.caption2.bold())
                    }
                    HStack(spacing: 16) {
                        Text("Frames: \(scan.frames ?? 0)")
                        Text("Depth: \(scan.has_depth == true ? "Yes" : "No")")
                        Text("Tags: \((scan.tags ?? []).map(String.init).joined(separator: ", "))")
                    }
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    if let err = scan.error {
                        Text("Error: \(err)").font(.caption).foregroundStyle(.red)
                    }
                }
                .padding(.vertical, 4)
            }
            .onDrop(of: [UTType.fileURL], isTargeted: nil) { providers in
                var urls: [URL] = []
                let group = DispatchGroup()
                for item in providers {
                    group.enter()
                    item.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { raw, _ in
                        if let data = raw as? Data, let u = URL(dataRepresentation: data, relativeTo: nil) {
                            urls.append(u)
                        }
                        group.leave()
                    }
                }
                group.notify(queue: .main) {
                    Task { await client.batchImportCaptures(urls: urls) }
                }
                return true
            }
            RawCapturePreviewView()
                .frame(maxHeight: 320)
        }
        .padding()
        .task {
            await client.refreshWorkspaceCatalog()
            await client.refreshWatchedImportDirs()
        }
    }
}

struct AprilTagNetworkSectionView: View {
    @ObservedObject var client: StudioBackendClient

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("AprilTag Session Connectivity Network").font(.title3.bold())
                    Spacer()
                    Button("Inspect Network Graph") { Task { await client.refreshNetworkGraph() } }
                }
                if let g = client.networkGraph {
                    GroupBox("Connectivity & Conditioning") {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Sessions: \(g.nodes.count) | Links: \(g.edges.count)")
                            if !g.disconnected_sessions.isEmpty {
                                Text("Disconnected: \(g.disconnected_sessions.joined(separator: ", "))")
                                    .foregroundStyle(.red)
                            }
                            if !g.weak_connections.isEmpty {
                                Text("Weak connections: \(g.weak_connections.joined(separator: "; "))")
                                    .foregroundStyle(.orange)
                            }
                            ForEach(g.recommendations, id: \.self) { rec in
                                Text("Recommendation: \(rec)").font(.caption)
                            }
                        }
                        .font(.caption)
                        .padding(4)
                    }
                    GroupBox("Edges (Tag 36h11)") {
                        ForEach(g.edges) { e in
                            HStack {
                                Text("\(e.a.prefix(12)) <-> \(e.b.prefix(12))").font(.caption.monospaced())
                                Spacer()
                                Text("Shared: \(e.shared_markers ?? 0) | Accepted: \(e.accepted_markers ?? 0) | Cond: \(e.geometric_conditioning ?? "-")")
                                    .font(.caption)
                            }
                            .padding(.vertical, 2)
                        }
                    }
                } else {
                    Text("Press \"Inspect Network Graph\" to load marker connectivity and independent validation summary.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .padding()
        }
        .task { await client.refreshNetworkGraph() }
    }
}

struct TexturesAndCompositionSectionView: View {
    let title: String
    @ObservedObject var client: StudioBackendClient
    @ObservedObject var mac: MacStudioModel

    @State private var datasetName: String = "cam-set-1"
    @State private var referenceSession: String = ""
    @State private var fallbackFovDeg: Double = 60.0
    @State private var selectedDataset: String = ""
    @State private var targetScene: String = ""
    @State private var outputScene: String = ""
    @State private var atlasSize: Int = 2048
    @State private var tagMaskMode: String = "prefer_clean"
    @State private var whiteBalance: Bool = true
    @State private var harmonize: Bool = true
    @State private var multiBand: Bool = true

    private func pickExternalPhotos() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.jpeg, .png, .tiff, .heic, .folder]
        panel.message = "Select photos or folders from DSLR / mirrorless / external cameras (AprilTag 36h11 markers detected automatically)"
        if panel.runModal() == .OK {
            let name = datasetName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? "cam-\(Int(Date().timeIntervalSince1970))"
                : datasetName.trimmingCharacters(in: .whitespacesAndNewlines)
            Task {
                await client.importExternalPhotos(
                    urls: panel.urls,
                    datasetName: name,
                    referenceSession: referenceSession.isEmpty ? nil : referenceSession,
                    fovDeg: fallbackFovDeg
                )
                selectedDataset = name
            }
        }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text(title).font(.title3.bold())
                    Spacer()
                    if client.externalPhotoBusy {
                        ProgressView().controlSize(.small)
                    }
                    Button("Refresh") {
                        Task {
                            await client.refreshWorkspaceCatalog()
                            await client.refreshExternalPhotoDatasets()
                        }
                    }
                }

                if title == "Textures" {
                    GroupBox("External Camera Photos -> AprilTag 36h11 -> High-Quality UV Textures") {
                        VStack(alignment: .leading, spacing: 10) {
                            Text("Import photos from DSLR, mirrorless, or other cameras. EXIF focal length is extracted automatically, AprilTag 36h11 markers align camera poses in metric 3D space, and Z-buffer occlusion-checked UV atlases preserve sharp details without altering original photos.")
                                .font(.caption)
                                .foregroundStyle(.secondary)

                            HStack {
                                TextField("Dataset name", text: $datasetName).frame(maxWidth: 180)
                                Picker("Reference scan", selection: $referenceSession) {
                                    Text("Workspace tag registry only").tag("")
                                    ForEach(client.scans) { s in
                                        Text(s.label ?? s.name).tag(s.name)
                                    }
                                }
                                .frame(maxWidth: 260)
                                Stepper("Fallback FOV: \(Int(fallbackFovDeg))°", value: $fallbackFovDeg, in: 20...110, step: 5)
                                    .frame(maxWidth: 190)
                                Button("Add Photos / Folder...") { pickExternalPhotos() }
                                    .buttonStyle(.borderedProminent)
                                    .disabled(client.externalPhotoBusy)
                            }

                            ZStack {
                                RoundedRectangle(cornerRadius: 8)
                                    .strokeBorder(style: StrokeStyle(lineWidth: 1.5, dash: [6]))
                                    .foregroundStyle(.secondary.opacity(0.6))
                                Text("Drag & drop JPG, PNG, TIFF, or HEIC photos / folders here")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .padding(10)
                            }
                            .frame(maxWidth: .infinity, minHeight: 42)
                            .onDrop(of: [UTType.fileURL], isTargeted: nil) { providers in
                                var urls: [URL] = []
                                let group = DispatchGroup()
                                for item in providers {
                                    group.enter()
                                    item.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { raw, _ in
                                        if let data = raw as? Data, let u = URL(dataRepresentation: data, relativeTo: nil) {
                                            urls.append(u)
                                        }
                                        group.leave()
                                    }
                                }
                                group.notify(queue: .main) {
                                    let name = datasetName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                        ? "cam-\(Int(Date().timeIntervalSince1970))"
                                        : datasetName.trimmingCharacters(in: .whitespacesAndNewlines)
                                    Task {
                                        await client.importExternalPhotos(
                                            urls: urls,
                                            datasetName: name,
                                            referenceSession: referenceSession.isEmpty ? nil : referenceSession,
                                            fovDeg: fallbackFovDeg
                                        )
                                        selectedDataset = name
                                    }
                                }
                                return true
                            }

                            if !client.externalPhotoStatus.isEmpty {
                                Text(client.externalPhotoStatus)
                                    .font(.caption.bold())
                                    .foregroundStyle(.blue)
                            }

                            if !client.externalPhotoDatasets.isEmpty {
                                Divider()
                                ForEach(client.externalPhotoDatasets) { ds in
                                    VStack(alignment: .leading, spacing: 4) {
                                        HStack {
                                            Text(ds.dataset).font(.headline)
                                            Text("Photos: \(ds.photo_count) | Posed: \(ds.posed_count) | Tag36h11 IDs: \(ds.detected_tag_ids.map(String.init).joined(separator: ", ").isEmpty ? "none" : ds.detected_tag_ids.map(String.init).joined(separator: ", "))")
                                                .font(.caption)
                                            Spacer()
                                            Button("Re-detect Tags & Poses") {
                                                Task {
                                                    await client.redetectExternalTags(
                                                        dataset: ds.dataset,
                                                        referenceSession: referenceSession.isEmpty ? ds.reference_session : referenceSession
                                                    )
                                                }
                                            }
                                            .disabled(client.externalPhotoBusy)
                                            Button("Select") { selectedDataset = ds.dataset }
                                        }
                                        if let photos = ds.photos {
                                            ForEach(photos.prefix(6)) { ph in
                                                HStack(spacing: 10) {
                                                    Text(ph.original_file).lineLimit(1)
                                                    Text("\(ph.rgb_width)×\(ph.rgb_height)")
                                                    Text("Tags: \(ph.detected_tag_ids.map(String.init).joined(separator: ","))")
                                                    if ph.pose_solved {
                                                        Text(ph.reproj_rmse_px.map { String(format: "Posed (%.2f px)", $0) } ?? "Posed")
                                                            .foregroundStyle(.green)
                                                    } else {
                                                        Text(ph.reason ?? "Unposed").foregroundStyle(.orange)
                                                    }
                                                }
                                                .font(.caption2.monospacedDigit())
                                            }
                                        }
                                    }
                                    .padding(.vertical, 4)
                                }

                                Divider()
                                Text("Bake High-Quality UV Texture onto Scene Copy").font(.subheadline.bold())
                                HStack {
                                    Picker("Photo Dataset", selection: $selectedDataset) {
                                        Text("Choose dataset...").tag("")
                                        ForEach(client.externalPhotoDatasets) { ds in
                                            Text("\(ds.dataset) (\(ds.posed_count)/\(ds.photo_count) posed)").tag(ds.dataset)
                                        }
                                    }
                                    Picker("Target Scene", selection: $targetScene) {
                                        Text("Choose scene...").tag("")
                                        ForEach(client.scenes) { sc in
                                            Text(sc.name).tag(sc.name)
                                        }
                                    }
                                    TextField("Output Scene (e.g. room-hires)", text: $outputScene)
                                        .frame(maxWidth: 200)
                                }
                                HStack {
                                    Picker("Atlas", selection: $atlasSize) {
                                        Text("1024×1024").tag(1024)
                                        Text("2048×2048").tag(2048)
                                        Text("4096×4096").tag(4096)
                                    }
                                    .frame(maxWidth: 160)
                                    Picker("AprilTags", selection: $tagMaskMode) {
                                        Text("Prefer Clean").tag("prefer_clean")
                                        Text("Strict Clean").tag("strict_clean")
                                        Text("Archival").tag("archival")
                                    }
                                    .frame(maxWidth: 180)
                                    Toggle("White Balance", isOn: $whiteBalance)
                                    Toggle("Harmonize", isOn: $harmonize)
                                    Toggle("Multi-band", isOn: $multiBand)
                                    Spacer()
                                    Button("Bake High-Quality Textures") {
                                        let dsUse = selectedDataset.isEmpty ? (client.externalPhotoDatasets.first?.dataset ?? "") : selectedDataset
                                        let tgtUse = targetScene.isEmpty ? (client.scenes.first?.name ?? "") : targetScene
                                        let outUse = outputScene.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                            ? "\(tgtUse)-\(dsUse)-uv"
                                            : outputScene.trimmingCharacters(in: .whitespacesAndNewlines)
                                        Task {
                                            await client.bakeExternalPhotoTextures(
                                                dataset: dsUse,
                                                targetScene: tgtUse,
                                                outputScene: outUse,
                                                atlasSize: atlasSize,
                                                tagMaskMode: tagMaskMode,
                                                whiteBalance: whiteBalance,
                                                harmonize: harmonize,
                                                multiBand: multiBand
                                            )
                                        }
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .disabled(client.externalPhotoBusy || client.externalPhotoDatasets.isEmpty || client.scenes.isEmpty)
                                }
                            }
                        }
                        .padding(6)
                    }
                }

                ForEach(client.scenes) { sc in
                    GroupBox(sc.name) {
                        HStack {
                            Text("Tiles: \(sc.tiles) | Appearance: \(sc.appearance_mode ?? "unknown") | Extendable: \(sc.extendable == true ? "Yes" : "No")")
                                .font(.caption)
                            Spacer()
                            Button("Reveal in Finder") {
                                let p = URL(fileURLWithPath: mac.workspacePath).appendingPathComponent("scenes").appendingPathComponent(sc.name)
                                NSWorkspace.shared.activateFileViewerSelecting([p])
                            }
                        }
                        .padding(4)
                    }
                }
                Text("Bounded UV block baking (`archival` / `prefer_clean` / `strict_clean`), exposure/white-balance harmonization, and scene composition remain available identically via Web Studio and CLI.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding()
        }
        .task {
            await client.refreshWorkspaceCatalog()
            await client.refreshExternalPhotoDatasets()
            if selectedDataset.isEmpty, let firstDs = client.externalPhotoDatasets.first {
                selectedDataset = firstDs.dataset
            }
            if targetScene.isEmpty, let firstSc = client.scenes.first {
                targetScene = firstSc.name
            }
        }
    }
}

struct MeasurementsWorkspaceView: View {
    @ObservedObject var client: StudioBackendClient

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text("Independent Measurement Validation Workspace").font(.title3.bold())
                GroupBox("Add Physical Ground-Truth Measurement") {
                    HStack {
                        Picker("Type", selection: $client.draftMeasurementType) {
                            Text("Laser distance").tag("laser_distance")
                            Text("Scale bar").tag("scale_bar")
                            Text("Surveyed marker").tag("surveyed_marker")
                            Text("Independent checkpoint").tag("independent_checkpoint")
                            Text("Machine dimension").tag("machine_dimension")
                            Text("Floor elevation").tag("floor_elevation")
                        }
                        .frame(maxWidth: 210)
                        TextField("Label", text: $client.draftMeasurementLabel).frame(maxWidth: 140)
                        TextField("Ref (m or x,y,z)", text: $client.draftMeasurementRef).frame(maxWidth: 160)
                        TextField("Obs (m or x,y,z)", text: $client.draftMeasurementObs).frame(maxWidth: 160)
                        Button("Add") {
                            Task {
                                await client.addMeasurement(
                                    type: client.draftMeasurementType,
                                    label: client.draftMeasurementLabel,
                                    referenceValue: client.draftMeasurementRef,
                                    observedValue: client.draftMeasurementObs
                                )
                                client.draftMeasurementLabel = ""
                                client.draftMeasurementRef = ""
                                client.draftMeasurementObs = ""
                            }
                        }
                    }
                    .padding(4)
                }

                if let rep = client.validationReport {
                    GroupBox("Independent Physical Accuracy Report") {
                        let s = rep.independent_accuracy
                        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 4) {
                            GridRow { Text("Count:"); Text("\(s.count)"); Text("MAE:"); Text(s.mean_absolute_error_m.map { String(format: "%.4f m", $0) } ?? "Unavailable") }
                            GridRow { Text("RMSE:"); Text(s.rmse_m.map { String(format: "%.4f m", $0) } ?? "Unavailable"); Text("P95:"); Text(s.p95_error_m.map { String(format: "%.4f m", $0) } ?? "Unavailable") }
                        }
                        .font(.caption.monospacedDigit())
                        Text(rep.epistemic_notice).font(.caption2).foregroundStyle(.secondary)
                    }
                }

                GroupBox("Recorded External Measurements (\(client.measurements.count))") {
                    ForEach(client.measurements) { item in
                        HStack {
                            Text("[\(item.type)] \(item.label ?? item.id)").font(.caption)
                            Spacer()
                            Text(item.abs_error_m.map { String(format: "err: %.2f mm", $0 * 1000.0) } ?? "-")
                                .font(.caption.monospacedDigit())
                        }
                    }
                }
            }
            .padding()
        }
        .task {
            await client.refreshValidation()
            await client.generateValidationReport()
        }
    }
}

struct ExportsSectionView: View {
    @ObservedObject var mac: MacStudioModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Exports & Archival Models").font(.title3.bold())
            List(mac.usdzFiles, id: \.self) { url in
                HStack {
                    Text(url.lastPathComponent).font(.body)
                    Spacer()
                    Text(url.deletingLastPathComponent().lastPathComponent).font(.caption).foregroundStyle(.secondary)
                    Button("Reveal") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                    Button("Open") { NSWorkspace.shared.open(url) }
                }
            }
        }
        .padding()
    }
}

struct SettingsSectionView: View {
    @ObservedObject var mac: MacStudioModel
    @ObservedObject var client: StudioBackendClient

    var body: some View {
        Form {
            Section("Execution & Resource Limits (SQLite Persisted)") {
                Picker("Metal Memory Policy", selection: $client.resourceLimits.metal_memory_policy) {
                    Text("Automatic").tag("automatic")
                    Text("Conservative").tag("conservative")
                    Text("Balanced").tag("balanced")
                    Text("Performance").tag("performance")
                }
                Stepper("Max Worker RAM: \(client.resourceLimits.max_worker_memory_mib) MiB",
                        value: $client.resourceLimits.max_worker_memory_mib, in: 512...32768, step: 512)
                Stepper("UV Cache Max: \(client.resourceLimits.uv_cache_max_mib) MiB",
                        value: $client.resourceLimits.uv_cache_max_mib, in: 64...2048, step: 64)
                Button("Save Resource Settings") { Task { await client.saveResourceLimits() } }
            }
            Section("LAN Auto-Transfer & Security") {
                LabeledContent("Endpoint", value: mac.lanEndpoint.isEmpty ? "Offline" : mac.lanEndpoint)
                Button("Pair iPhone (QR Code)...") { mac.showPairingSheet = true }
                    .disabled(mac.lanEndpoint.isEmpty || mac.transferToken.count < 32)
                Button("AirDrop CA Certificate") { mac.airDropCACertificate() }
                    .disabled(mac.caCertPath.isEmpty)
            }
        }
        .formStyle(.grouped)
        .padding()
        .task { await client.refreshDiagnosticsAndJobs() }
    }
}
