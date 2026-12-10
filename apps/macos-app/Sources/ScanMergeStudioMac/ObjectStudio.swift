import SwiftUI
import AppKit

@MainActor
final class ObjectStudioModel: ObservableObject {
    @Published var catalog: ObjectCatalog?
    @Published var selection = ""
    @Published var detail = "preview"
    @Published var message = ""
    @Published var busy = false
    @Published var progress: Double?
    var selected: ObjectInput? { catalog?.inputs.first { $0.id == selection } }
    private let base = URL(string: "http://127.0.0.1:8765")!

    private func request<T: Decodable>(_ path: String, _ body: [String: String]? = nil) async throws -> T {
        var req = URLRequest(url: base.appendingPathComponent(path), cachePolicy: .reloadIgnoringLocalCacheData)
        if let body {
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.setValue(base.absoluteString, forHTTPHeaderField: "Origin")
            req.httpBody = try JSONEncoder().encode(body)
        }
        let (data, response) = try await URLSession.shared.data(for: req)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let info = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            throw ObjectIssue(info?["detail"] as? String ?? "Object API unavailable. Update and restart Local Studio, then refresh.")
        }
        return try JSONDecoder().decode(T.self, from: data)
    }

    private func load() async throws {
        let value: ObjectCatalog = try await request("api/object-inputs")
        catalog = value
        if selected == nil { selection = value.inputs.first?.id ?? "" }
    }
    func refresh() async {
        guard !busy else { return }
        busy = true; defer { busy = false }
        do { try await load() }
        catch { catalog = nil; message = error.localizedDescription }
    }
    func importTake(repo: URL?) async {
        guard !busy, let workspace = catalog?.workspace else { return }
        guard let repo else { message = "Local repository and .venv are required for verified import."; return }
        busy = true; defer { busy = false }
        let panel = NSOpenPanel()
        panel.message = "Select the exported take folder containing take.json, photos and metadata."
        panel.canChooseDirectories = true; panel.canChooseFiles = false; panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let source = panel.url else { return }
        message = "Copying and verifying the complete take…"; progress = nil
        do {
            try await load()
            guard catalog?.workspace == workspace else { throw ObjectIssue("Workspace changed. Select the take again.") }
            let item = try await Task.detached(priority: .utility) {
                let proc = Process(), pipe = Pipe()
                proc.executableURL = repo.appendingPathComponent(".venv/bin/python")
                proc.currentDirectoryURL = repo
                proc.arguments = ["-m", "scanmerge3d.object_take", source.path, workspace]
                proc.standardOutput = pipe; proc.standardError = pipe
                try proc.run()
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                proc.waitUntilExit()
                guard proc.terminationStatus == 0 else { throw ObjectIssue(String(decoding: data, as: UTF8.self)) }
                return try JSONDecoder().decode(ObjectInput.self, from: data)
            }.value
            selection = item.id
            try await load()
            message = "Archived and verified in \(workspace)/object-takes/\(item.folder)."
        } catch { message = error.localizedDescription }
    }
    func run() async -> URL? {
        guard !busy, let input = selected, let catalog, input.count >= catalog.minimum else { return nil }
        busy = true; progress = nil; defer { busy = false; progress = nil }
        do {
            struct Ticket: Decodable { let id: String }
            let ticket: Ticket = try await request("api/photos/reconstruct", ["folder":input.folder, "kind":input.kind, "workspace":catalog.workspace, "detail":detail])
            message = "Queued: \(input.label)"
            while true {
                let job: ObjectJob = try await request("api/jobs/" + ticket.id)
                guard job.id == ticket.id else { throw ObjectIssue("Unexpected job identity") }
                progress = job.progress
                message = job.stage + (job.last_warning.map { " · " + $0.event } ?? "")
                switch job.state {
                case "complete": return try job.completedModel(workspace: catalog.workspace)
                case "failed": throw ObjectIssue(job.worker_error ?? job.error ?? "Object Capture failed")
                case "cancelled", "paused": throw ObjectIssue(job.error ?? job.stage)
                case "queued", "running": try await Task.sleep(for: .seconds(1))
                default: throw ObjectIssue("Unexpected job state: " + job.state)
                }
            }
        } catch { message = error.localizedDescription; return nil }
    }
}

struct ObjectStudioControls: View {
    @ObservedObject var objects: ObjectStudioModel
    @ObservedObject var mac: MacStudioModel
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Active Studio workspace: " + (objects.catalog?.workspace ?? "not connected"))
                .font(.caption).textSelection(.enabled)
            HStack {
                Button("Import iOS Object Take…") { Task { await objects.importTake(repo: mac.repoRootURL()) } }
                    .disabled(objects.catalog == nil)
                Button("Refresh Inputs") { Task { await objects.refresh() } }
                Picker("Input", selection: $objects.selection) {
                    if objects.catalog?.inputs.isEmpty != false { Text("No photo sets").tag("") }
                    ForEach(objects.catalog?.inputs ?? []) { item in
                        Text(item.label + " · " + (item.kind == "take" ? String(item.folder.prefix(8)) : "folder")).tag(item.id)
                    }
                }
            }.disabled(objects.busy)
            if let catalog = objects.catalog {
                Text((objects.selected.map { "\($0.state) · \($0.count) images. " } ?? "") + "At least \(catalog.minimum) overlapping images required; no room placement.").font(.caption)
                if !catalog.worker_configured { Text("Worker unavailable. Build scanmerge-objectcapture and restart Studio.").foregroundStyle(.orange) }
                if !catalog.warnings.isEmpty { DisclosureGroup("Input diagnostics (\(catalog.warnings.count))") { ScrollView { Text(catalog.warnings.joined(separator: "\n")) }.frame(maxHeight: 75) } }
            }
            HStack {
                Picker("Quality", selection: $objects.detail) {
                    ForEach(["preview", "medium", "full", "raw"], id: \.self) { Text($0.capitalized).tag($0) }
                }.frame(maxWidth: 180).disabled(objects.busy)
                Button("Run Object Capture") { Task { if let model = await objects.run() { mac.selectedModel = model } } }
                    .disabled(objects.busy || !mac.objectCaptureSupported || objects.catalog?.worker_configured != true || (objects.selected?.count ?? 0) < (objects.catalog?.minimum ?? 20))
                if objects.busy { if let p = objects.progress { ProgressView(value: p).frame(width: 100) } else { ProgressView().controlSize(.small) } }
            }
            if !objects.message.isEmpty { Text(objects.message).font(.caption).textSelection(.enabled).lineLimit(4) }
        }.frame(maxWidth: .infinity, alignment: .leading)
        .task(id: mac.studioRunning) { await objects.refresh() }
    }
}
