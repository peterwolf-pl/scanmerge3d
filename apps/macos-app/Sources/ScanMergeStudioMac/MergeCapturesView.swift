import SwiftUI

private struct MergeCatalog: Decodable {
    let workspace: String
    let captures: [StudioCapture]
}

private struct MergeSubmission: Encodable {
    let workspace: String
    let reference: String
    let sessions: [String]
    let refine: Bool
    let mode: String? // Omitted for the default AprilTag protocol.
    let manual_start: ManualMergeStart?
}

struct ManualMergeScope: Hashable, Identifiable {
    let workspace: String
    let reference: String
    let moving: String
    var id: Self { self }
}

struct ManualMergeStart: Encodable {
    struct Selection: Encodable {
        let capture: String
        let preview_token: String
        let indices: [Int]
    }
    let moving: Selection
    let reference: Selection
}

enum MergeMode: String, CaseIterable {
    case apriltag, geometry

    var maximumCaptures: Int { self == .geometry ? 2 : 100 }
}

private struct MergeJob: Decodable {
    enum Phase: String, Decodable { case queued, running, complete, failed }
    let state: Phase
    let stage: String
    let error: String?
    let vertices: Int?
    let notices: [String]?
}

private struct ScanTagRow: Decodable {
    let name: String
    let tags: [Int]?
}

struct RegisteredMarker: Decodable, Identifiable {
    let tag_id: Int
    let measured_size_m: Double
    var id: Int { tag_id }
}

private enum MergeClient {
    static let origin = "http://127.0.0.1:8765"
    static let api = URL(string: origin + "/api")!
    static let endpoint = api.appending(component: "merge")

    static func json<T: Decodable>(_ type: T.Type, _ request: URLRequest) async throws -> T {
        let data = try await RawCapturePreviewClient.request(request, limit: 8 * 1024 * 1024,
                                                             mimeType: "application/json")
        return try JSONDecoder().decode(type, from: data)
    }

    static func catalog() async throws -> MergeCatalog {
        try await json(MergeCatalog.self, URLRequest(url: endpoint))
    }

    static func submit(_ selection: MergeSubmission) async throws -> String {
        struct Submitted: Decodable { let id: String }
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue(origin, forHTTPHeaderField: "Origin")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(selection)
        let id = try await json(Submitted.self, request).id
        guard id.utf8.count == 32, id.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }) else {
            throw CapturePreviewError.invalidResponse
        }
        return id
    }

    static func status(_ id: String) async throws -> MergeJob {
        try await json(MergeJob.self, URLRequest(url: api.appending(component: "jobs").appending(component: id)))
    }

    static func preview(_ id: String) async throws -> CapturePointCloud {
        let url = endpoint.appending(component: id).appending(component: "preview")
        let data = try await RawCapturePreviewClient.request(URLRequest(url: url), limit: CapturePointCloud.maxBytes,
                                                             mimeType: "application/octet-stream")
        return try CapturePointCloud(data: data)
    }

    static func scanTags() async throws -> [String: [Int]] {
        let rows = try await json([ScanTagRow].self, URLRequest(url: api.appending(component: "scans")))
        return Dictionary(uniqueKeysWithValues: rows.map { ($0.name, $0.tags ?? []) })
    }

    static func markers() async throws -> [RegisteredMarker] {
        try await json([RegisteredMarker].self, URLRequest(url: api.appending(component: "markers")))
    }

    static func saveMarker(tagID: Int, widthMM: Double) async throws {
        struct Payload: Encodable {
            let tag_id: Int
            let measured_size_m: Double
            let floor: String
            let room: String
            let note: String
        }
        struct Reply: Decodable { let ok: Bool? }
        var req = URLRequest(url: api.appending(component: "markers").appending(component: String(tagID)))
        req.httpMethod = "PUT"
        req.setValue(origin, forHTTPHeaderField: "Origin")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONEncoder().encode(Payload(
            tag_id: tagID,
            measured_size_m: widthMM / 1000.0,
            floor: "",
            room: "",
            note: "Registered from ScanMerge3D Mac App"
        ))
        _ = try await json(Reply.self, req)
    }
}

@MainActor final class MergeCapturesModel: ObservableObject {
    @Published fileprivate var catalog: MergeCatalog?
    @Published var selected = Set<String>()
    @Published var reference: String?
    @Published var mode: MergeMode = .apriltag
    @Published var refine = true
    @Published private(set) var busy = false
    @Published private(set) var stage: String?
    @Published private(set) var failure: String?
    @Published private(set) var cloud: CapturePointCloud?
    @Published private(set) var vertices: Int?
    @Published private(set) var resultReference: String?
    @Published private(set) var notices: [String] = []
    @Published private(set) var downloadURL: URL?
    @Published private(set) var tagsByCapture: [String: [Int]] = [:]
    @Published private(set) var registeredMarkers: [RegisteredMarker] = []
    @Published var tagWidthMMText: String = "160"
    @Published var singleTagIDText: String = ""
    @Published private(set) var markerFeedback: String?
    private var finishedID: String?
    @Published private var failedCoarseSelection: ManualMergeScope?

    var geometryScope: ManualMergeScope? {
        guard mode == .geometry, let workspace = catalog?.workspace, selected.count == 2,
              let reference, selected.contains(reference), let moving = selected.first(where: { $0 != reference })
        else { return nil }
        return ManualMergeScope(workspace: workspace, reference: reference, moving: moving)
    }

    var manualScope: ManualMergeScope? {
        guard !busy, geometryScope == failedCoarseSelection else { return nil }
        return failedCoarseSelection
    }

    func clearManualFallback() { failedCoarseSelection = nil }

    var canSubmit: Bool {
        catalog != nil && (2...mode.maximumCaptures).contains(selected.count)
            && reference.map(selected.contains) == true && !busy
    }

    var detectedTags: [Int] {
        let source = selected.isEmpty ? Array(tagsByCapture.keys) : Array(selected)
        return Array(Set(source.flatMap { tagsByCapture[$0] ?? [] })).sorted()
    }

    func refreshMarkers() async {
        do {
            async let tagsTask = MergeClient.scanTags()
            async let markersTask = MergeClient.markers()
            let (tags, markers) = try await (tagsTask, markersTask)
            tagsByCapture = tags
            registeredMarkers = markers
            if singleTagIDText.isEmpty, let first = detectedTags.first {
                singleTagIDText = String(first)
            }
        } catch {
            markerFeedback = error.localizedDescription
        }
    }

    func saveAllDetectedTags() {
        let clean = tagWidthMMText.replacingOccurrences(of: ",", with: ".").trimmingCharacters(in: .whitespacesAndNewlines)
        guard let mm = Double(clean), mm >= 20, mm <= 250 else {
            markerFeedback = "Enter measured black-border width between 20 and 250 mm."
            return
        }
        let ids = detectedTags
        guard !ids.isEmpty else {
            markerFeedback = "No AprilTag IDs detected in the captures; enter Tag ID manually."
            return
        }
        busy = true
        markerFeedback = nil
        Task {
            defer { busy = false }
            do {
                for id in ids {
                    try await MergeClient.saveMarker(tagID: id, widthMM: mm)
                }
                await refreshMarkers()
                markerFeedback = "Saved \(ids.count) tag(s) at \(String(format: "%.1f", mm)) mm."
            } catch {
                markerFeedback = error.localizedDescription
            }
        }
    }

    func saveSingleTag() {
        let cleanID = singleTagIDText.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanMM = tagWidthMMText.replacingOccurrences(of: ",", with: ".").trimmingCharacters(in: .whitespacesAndNewlines)
        guard let id = Int(cleanID), (0...586).contains(id) else {
            markerFeedback = "Enter Tag36h11 ID between 0 and 586."
            return
        }
        guard let mm = Double(cleanMM), mm >= 20, mm <= 250 else {
            markerFeedback = "Enter measured black-border width between 20 and 250 mm."
            return
        }
        busy = true
        markerFeedback = nil
        Task {
            defer { busy = false }
            do {
                try await MergeClient.saveMarker(tagID: id, widthMM: mm)
                await refreshMarkers()
                markerFeedback = "Saved tag #\(id) at \(String(format: "%.1f", mm)) mm."
            } catch {
                markerFeedback = error.localizedDescription
            }
        }
    }

    func refresh() {
        guard !busy else { return }
        busy = true
        failure = nil
        clearManualFallback()
        stage = "Loading complete LiDAR captures…"
        Task {
            defer { busy = false; stage = nil }
            do {
                let updated = try await MergeClient.catalog()
                if catalog?.workspace != updated.workspace {
                    selected = []
                    clearResult()
                }
                selected.formIntersection(updated.captures.map(\.name))
                if let reference, !selected.contains(reference) { self.reference = nil }
                catalog = updated
                await refreshMarkers()
            } catch {
                catalog = nil
                failure = error.localizedDescription
            }
        }
    }

    func select(_ name: String, included: Bool) {
        if included {
            guard selected.count < mode.maximumCaptures else { return }
            selected.insert(name)
        } else {
            selected.remove(name)
            if reference == name { reference = nil }
        }
    }

    func submit(manual: ManualMergeStart? = nil, scope: ManualMergeScope? = nil) {
        guard canSubmit, let catalog, let reference else { return }
        if manual != nil {
            guard let scope, manualScope == scope else { return }
        } else {
            clearManualFallback()
        }
        let geometryScope = self.geometryScope
        let spec = MergeSubmission(workspace: catalog.workspace, reference: reference,
                                   sessions: catalog.captures.map(\.name).filter(selected.contains),
                                   refine: mode == .apriltag && refine,
                                   mode: mode == .geometry ? mode.rawValue : nil,
                                   manual_start: manual)
        busy = true
        clearResult()
        failure = nil
        stage = "Submitting merge…"
        Task {
            defer { busy = false; stage = nil }
            do {
                let id = try await MergeClient.submit(spec)
                while true {
                    let job = try await MergeClient.status(id)
                    stage = job.stage
                    switch job.state {
                    case .queued, .running:
                        try await Task.sleep(for: .seconds(1))
                    case .failed:
                        failure = job.error ?? "Studio rejected the merge."
                        if manual == nil, job.error == "No geometrically supported coarse pose; insufficient distinctive overlap" {
                            failedCoarseSelection = geometryScope
                        }
                        return
                    case .complete:
                        clearManualFallback()
                        finishedID = id
                        vertices = job.vertices
                        resultReference = spec.reference
                        notices = job.notices ?? []
                        downloadURL = MergeClient.endpoint.appending(component: id).appending(component: "download")
                        stage = "Loading aligned preview…"
                        await loadPreview(id)
                        return
                    }
                }
            } catch {
                failure = error.localizedDescription
            }
        }
    }

    func retryPreview() {
        guard !busy, let finishedID else { return }
        busy = true
        stage = "Loading aligned preview…"
        Task {
            await loadPreview(finishedID)
            busy = false
            stage = nil
        }
    }

    private func loadPreview(_ id: String) async {
        failure = nil
        do { cloud = try await MergeClient.preview(id) }
        catch { failure = "Preview unavailable: \(error.localizedDescription)" }
    }

    private func clearResult() {
        cloud = nil
        vertices = nil
        resultReference = nil
        notices = []
        downloadURL = nil
        finishedID = nil
    }
}

struct MergeCapturesView: View {
    @ObservedObject var model: MergeCapturesModel
    @State private var fitID = UUID()
    @State private var manualSheet: ManualMergeScope?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Merge overlapping LiDAR captures").font(.headline)
                Spacer()
                Button("Refresh Captures") { model.refresh() }.disabled(model.busy)
            }
            if let catalog = model.catalog {
                Text("Active Studio workspace: \(catalog.workspace)").font(.caption).textSelection(.enabled)
                Picker("Alignment", selection: $model.mode) {
                    Text("AprilTag (default)").tag(MergeMode.apriltag)
                    Text("Geometry only (no tags)").tag(MergeMode.geometry)
                }
                .pickerStyle(.segmented).disabled(model.busy)
                if model.mode == .geometry {
                    Text("Select exactly two captures with substantial overlap on distinctive 3D surfaces. Repeated or featureless geometry may be rejected.")
                        .font(.caption).foregroundStyle(.secondary)
                    if model.selected.count > 2 {
                        Text("Deselect captures until exactly two remain.").font(.caption)
                    }
                } else {
                    Text("Select 2–100 complete captures connected by measured AprilTags, then choose the reference frame.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if catalog.captures.count < 2 {
                    Text("At least two complete LiDAR captures are needed in this workspace.")
                }
                List(catalog.captures) { capture in
                    Toggle(capture.label.map { "\($0) — \(capture.name)" } ?? capture.name,
                           isOn: Binding(get: { model.selected.contains(capture.name) },
                                         set: { model.select(capture.name, included: $0) }))
                        .disabled(model.selected.count >= model.mode.maximumCaptures && !model.selected.contains(capture.name))
                }
                .frame(height: 124).disabled(model.busy)
                HStack {
                    Picker("Reference capture", selection: $model.reference) {
                        Text("Choose reference…").tag(nil as String?)
                        ForEach(catalog.captures.filter { model.selected.contains($0.name) }) { capture in
                            Text(capture.name).tag(Optional(capture.name))
                        }
                    }
                    if model.mode == .apriltag {
                        Toggle("Try conservative refinement", isOn: $model.refine)
                    }
                }
                .disabled(model.busy)
                if model.mode == .apriltag {
                    aprilTagRegistryBar
                }
                HStack {
                    Button("Align and Merge \(model.selected.count) Captures") { model.submit() }
                        .buttonStyle(.borderedProminent).disabled(!model.canSubmit)
                    if let scope = model.manualScope {
                        Button("Choose Manual Start Points…") { manualSheet = scope }
                    }
                }
            } else if !model.busy {
                Text("Start Local Studio on this Mac, then refresh captures.").font(.caption)
            }
            if let stage = model.stage { ProgressView(stage) }
            if let failure = model.failure { Text(failure).foregroundStyle(.red).textSelection(.enabled) }
            if let url = model.downloadURL {
                HStack {
                    Text("\(model.vertices?.formatted() ?? "—") merged points · meters · not deduplicated").font(.caption)
                    Spacer()
                    Link("Download Merged PLY", destination: url)
                    if model.cloud == nil && !model.busy { Button("Retry Preview") { model.retryPreview() } }
                    if model.cloud != nil { Button("Fit View") { fitID = UUID() } }
                }
                if let reference = model.resultReference {
                    Text("Result reference: \(reference)").font(.caption).foregroundStyle(.secondary)
                }
                ForEach(model.notices, id: \.self) { Text($0).font(.caption).foregroundStyle(.secondary) }
                Text("Review aligned overlap. Registration is not an independent accuracy check.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let cloud = model.cloud {
                CaptureCloudSceneView(cloud: cloud).id(fitID)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
            } else { Spacer(minLength: 0) }
        }
        .onAppear { if model.catalog == nil { model.refresh() } }
        .onChange(of: model.downloadURL) { _, _ in fitID = UUID() }
        .onChange(of: model.geometryScope) { _, _ in model.clearManualFallback() }
        .sheet(item: $manualSheet) { scope in
            ManualAlignmentSheet(scope: scope) { start in model.submit(manual: start, scope: scope) }
        }
    }

    private var aprilTagRegistryBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("AprilTag widths (mm):")
                    .font(.caption.weight(.semibold))
                TextField("mm (20-250)", text: $model.tagWidthMMText)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 82)
                Button("Save All Detected (\(model.detectedTags.count))") {
                    model.saveAllDetectedTags()
                }
                .disabled(model.busy || model.detectedTags.isEmpty)
                Divider().frame(height: 16)
                Text("ID:")
                    .font(.caption)
                TextField("0-586", text: $model.singleTagIDText)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 58)
                Button("Save Tag") {
                    model.saveSingleTag()
                }
                .disabled(model.busy)
                Spacer()
                Button("Reload Tags") {
                    Task { await model.refreshMarkers() }
                }
                .font(.caption)
                .disabled(model.busy)
            }
            HStack(spacing: 12) {
                let detText = model.detectedTags.isEmpty ? "none" : model.detectedTags.map(String.init).joined(separator: ", ")
                let regText = model.registeredMarkers.isEmpty
                    ? "none registered yet"
                    : model.registeredMarkers.map { "#\($0.tag_id): \(Int(round($0.measured_size_m * 1000)))mm" }.joined(separator: ", ")
                Text("Detected: \(detText) • Registered: \(regText)")
                    .font(.caption2)
                    .foregroundStyle(model.registeredMarkers.isEmpty ? .orange : .secondary)
                    .lineLimit(2)
            }
            if let feedback = model.markerFeedback {
                Text(feedback)
                    .font(.caption2)
                    .foregroundStyle(feedback.hasPrefix("Saved") ? .green : .orange)
            }
        }
        .padding(8)
        .background(Color.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 6))
    }
}
