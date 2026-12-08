import SwiftUI

struct ReconstructionPresetPayload: Decodable {
    let profile_id: String
    let name: String
    let voxel_mm: Double
    let tile_cells: Int
    let halo_cells: Int
    let frame_step: Int
    let min_confidence: Int
    let atlas_size: Int
    let bundle_adjust: Bool
    let tsdf_backend: String
}

struct ReconstructionProfilesResponse: Decodable {
    let recommended_profile: String
    let presets: [String: ReconstructionPresetPayload]
    let operation_modes: [String]
    let backends: [String]
}

struct ReconstructionEstimateResponse: Decodable {
    let backend: String
    let operation_mode: String
    let estimated_voxels: Int
    let estimated_tiles: Int
    let estimated_non_empty_tiles: Int
    let peak_working_memory_mib: Double
    let gpu_memory_mib: Double
    let temp_disk_mib: Double
    let texture_memory_mib: Double
    let expected_output_mib: Double
    let exceeds_limits: Bool
    let warnings: [String]
}

@MainActor
final class ReconstructionModel: ObservableObject {
    @Published var availableCaptures: [String] = []
    @Published var selectedCaptures: Set<String> = []
    @Published var sceneName: String = "room-01"
    @Published var profile: String = "auto_hardware"
    @Published var operationMode: String = "full"
    @Published var voxelMm: Double = 20.0
    @Published var tileCells: Int = 96
    @Published var haloCells: Int = 4
    @Published var frameStep: Int = 2
    @Published var minConfidence: Int = 2
    @Published var atlasSize: Int = 1024
    @Published var tsdfBackend: String = "auto"
    @Published var appearanceMode: String = "uv"
    @Published var bundleAdjust: Bool = true
    @Published var weldSeams: Bool = false
    @Published var tagMaskMode: String = "prefer_clean"
    @Published var blockSize: Int = 256
    @Published var roomFilter: String = ""
    @Published var baseScene: String = ""
    @Published var presets: [String: ReconstructionPresetPayload] = [:]
    @Published var estimate: ReconstructionEstimateResponse?
    @Published var statusLine: String = "Select session(s) and estimate or reconstruct."
    @Published var isBusy: Bool = false

    private let baseURL = URL(string: "http://127.0.0.1:8765")!

    func refreshProfilesAndCaptures(captures: [String]) async {
        availableCaptures = captures
        if selectedCaptures.isEmpty, let first = captures.first {
            selectedCaptures = [first]
        }
        guard let url = URL(string: "http://127.0.0.1:8765/api/reconstruction/profiles") else { return }
        do {
            let (data, _) = try await URLSession.shared.data(from: url)
            let decoded = try JSONDecoder().decode(ReconstructionProfilesResponse.self, from: data)
            presets = decoded.presets
            applyProfile(profile)
        } catch {
            statusLine = "Studio profiles unavailable: \(error.localizedDescription)"
        }
    }

    func applyProfile(_ key: String) {
        profile = key
        guard let p = presets[key] else { return }
        voxelMm = p.voxel_mm
        tileCells = p.tile_cells
        haloCells = p.halo_cells
        frameStep = p.frame_step
        minConfidence = p.min_confidence
        atlasSize = p.atlas_size
        bundleAdjust = p.bundle_adjust
        tsdfBackend = p.tsdf_backend
    }

    private func payloadDict(includeSceneName: Bool) -> [String: Any] {
        var d: [String: Any] = [
            "sessions": Array(selectedCaptures).sorted(),
            "profile": profile,
            "operation_mode": operationMode,
            "voxel_mm": voxelMm,
            "tile_cells": tileCells,
            "halo_cells": haloCells,
            "frame_step": frameStep,
            "min_confidence": minConfidence,
            "colorize": operationMode != "geometry_only" && appearanceMode != "none",
            "appearance_mode": operationMode == "geometry_only" ? "none" : appearanceMode,
            "atlas_size": atlasSize,
            "tag_mask_mode": tagMaskMode,
            "mask_tags": tagMaskMode != "archival",
            "block_size": blockSize,
            "bundle_adjust": bundleAdjust,
            "weld_seams": weldSeams,
            "tsdf_backend": tsdfBackend,
            "room": roomFilter.trimmingCharacters(in: .whitespacesAndNewlines),
        ]
        if !baseScene.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            d["base_scene"] = baseScene.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if includeSceneName {
            d["scene_name"] = sceneName.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return d
    }

    func estimateWorkload() async {
        isBusy = true
        defer { isBusy = false }
        do {
            var req = URLRequest(url: baseURL.appendingPathComponent("api/reconstruct/estimate"))
            req.httpMethod = "POST"
            req.setValue("http://127.0.0.1:8765", forHTTPHeaderField: "Origin")
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: payloadDict(includeSceneName: false))
            let (data, resp) = try await URLSession.shared.data(for: req)
            if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                statusLine = String(data: data, encoding: .utf8) ?? "Estimate error"
                return
            }
            estimate = try JSONDecoder().decode(ReconstructionEstimateResponse.self, from: data)
            statusLine = "Workload estimate updated (no duration invented)."
        } catch {
            statusLine = error.localizedDescription
        }
    }

    func launchReconstruction() async {
        isBusy = true
        defer { isBusy = false }
        do {
            var req = URLRequest(url: baseURL.appendingPathComponent("api/reconstruct"))
            req.httpMethod = "POST"
            req.setValue("http://127.0.0.1:8765", forHTTPHeaderField: "Origin")
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: payloadDict(includeSceneName: true))
            let (data, resp) = try await URLSession.shared.data(for: req)
            if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                statusLine = String(data: data, encoding: .utf8) ?? "Submit failed"
                return
            }
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let jobID = obj["id"] as? String {
                statusLine = "Submitted reconstruction job \(jobID.prefix(8)) (\(profile) / \(operationMode))"
            }
        } catch {
            statusLine = error.localizedDescription
        }
    }
}

struct ReconstructionView: View {
    @ObservedObject var model: ReconstructionModel
    let workspaceCaptures: [String]
    let workspaceScenes: [String]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("High-Performance TSDF Reconstruction & Workload Estimator")
                    .font(.title3.bold())

                HStack(alignment: .top, spacing: 16) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Captures").font(.headline)
                        List(workspaceCaptures, id: \.self) { cap in
                            Toggle(cap, isOn: Binding(
                                get: { model.selectedCaptures.contains(cap) },
                                set: { on in if on { model.selectedCaptures.insert(cap) } else { model.selectedCaptures.remove(cap) } }
                            ))
                        }
                        .frame(minHeight: 140, maxHeight: 220)
                    }

                    VStack(alignment: .leading, spacing: 8) {
                        TextField("Scene name", text: $model.sceneName).textFieldStyle(.roundedBorder)

                        Picker("Profile", selection: Binding(
                            get: { model.profile },
                            set: { model.applyProfile($0) }
                        )) {
                            Text("Automatic (Hardware)").tag("auto_hardware")
                            Text("Preview (50 mm)").tag("preview")
                            Text("Standard (20 mm)").tag("standard")
                            Text("High (10 mm)").tag("high")
                            Text("Ultra (5 mm)").tag("ultra")
                            Text("Custom").tag("custom")
                        }

                        Picker("Operation", selection: $model.operationMode) {
                            Text("Full reconstruction").tag("full")
                            Text("Geometry only").tag("geometry_only")
                            Text("Texture only").tag("texture_only")
                            Text("Selected region").tag("selected_region")
                            Text("Selected room").tag("selected_room")
                            Text("Incremental extend").tag("incremental")
                        }

                        Picker("TSDF Backend", selection: $model.tsdfBackend) {
                            Text("Auto (Metal GPU)").tag("auto")
                            Text("Metal GPU").tag("metal")
                            Text("CPU Dense Reference").tag("cpu")
                            Text("Sparse Block-Hashed TSDF").tag("sparse")
                        }

                        HStack {
                            Text("Voxel (mm)")
                            TextField("mm", value: $model.voxelMm, format: .number).frame(width: 60)
                            Text("Tile cells")
                            TextField("cells", value: $model.tileCells, format: .number).frame(width: 55)
                            Text("Halo")
                            TextField("halo", value: $model.haloCells, format: .number).frame(width: 45)
                        }

                        HStack {
                            Picker("UV Atlas", selection: $model.atlasSize) {
                                Text("512").tag(512)
                                Text("1024").tag(1024)
                                Text("2048").tag(2048)
                                Text("4096").tag(4096)
                            }
                            Picker("Block", selection: $model.blockSize) {
                                Text("128").tag(128)
                                Text("256").tag(256)
                                Text("512").tag(512)
                            }
                            Picker("Step", selection: $model.frameStep) {
                                Text("1").tag(1)
                                Text("2").tag(2)
                                Text("4").tag(4)
                            }
                        }

                        Picker("AprilTag Mask", selection: $model.tagMaskMode) {
                            Text("Prefer clean").tag("prefer_clean")
                            Text("Strict clean").tag("strict_clean")
                            Text("Archival").tag("archival")
                        }

                        if model.operationMode == "selected_room" {
                            TextField("Room label", text: $model.roomFilter).textFieldStyle(.roundedBorder)
                        }
                        if model.operationMode == "incremental" || model.operationMode == "texture_only" {
                            Picker("Base scene", selection: $model.baseScene) {
                                Text("Select scene...").tag("")
                                ForEach(workspaceScenes, id: \.self) { Text($0).tag($0) }
                            }
                        }
                        Toggle("Submap Bundle Adjustment", isOn: $model.bundleAdjust)
                        Toggle("Weld Tile Boundary Seams", isOn: $model.weldSeams)
                    }
                }

                HStack {
                    Button("Estimate Workload") { Task { await model.estimateWorkload() } }
                        .disabled(model.isBusy)
                    Button("Reconstruct Scene") { Task { await model.launchReconstruction() } }
                        .buttonStyle(.borderedProminent)
                        .disabled(model.isBusy)
                    Text(model.statusLine).font(.caption).foregroundStyle(.secondary)
                }

                if let est = model.estimate {
                    GroupBox("Pre-Flight Workload Estimate") {
                        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 4) {
                            GridRow { Text("Voxels:"); Text("\(est.estimated_voxels)"); Text("Tiles (Active / Total):"); Text("\(est.estimated_non_empty_tiles) / \(est.estimated_tiles)") }
                            GridRow { Text("Peak RAM:"); Text(String(format: "%.1f MiB", est.peak_working_memory_mib)); Text("GPU Memory:"); Text(String(format: "%.1f MiB", est.gpu_memory_mib)) }
                            GridRow { Text("Temp Disk:"); Text(String(format: "%.1f MiB", est.temp_disk_mib)); Text("Texture RAM:"); Text(String(format: "%.1f MiB", est.texture_memory_mib)) }
                            GridRow { Text("Expected Output:"); Text(String(format: "%.1f MiB", est.expected_output_mib)); Text("Backend:"); Text(est.backend) }
                        }
                        .font(.caption)
                        ForEach(est.warnings, id: \.self) { w in
                            Text("Warning: \(w)").font(.caption).foregroundStyle(.orange)
                        }
                    }
                }
            }
            .padding()
        }
        .task { await model.refreshProfilesAndCaptures(captures: workspaceCaptures) }
    }
}
