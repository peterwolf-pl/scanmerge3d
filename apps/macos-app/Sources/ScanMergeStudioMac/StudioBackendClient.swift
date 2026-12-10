import Foundation
import simd

struct PersistedJob: Identifiable, Decodable {
    let id: String
    let kind: String?
    let state: String
    let stage: String
    let progress: Double?
    let error: String?
    let scene_name: String?
    let resumable: Bool?
    let stage_timings_s: [String: Double]?
    let tile_checkpoints: [String: Int]?
    let texture_checkpoints: [String: Int]?
}

struct JobLogEntry: Identifiable, Decodable {
    let id: Int
    let ts: Double
    let level: String
    let message: String
}

struct ResourceLimitsPayload: Codable {
    var max_concurrent_jobs: Int
    var metal_memory_policy: String
    var max_worker_memory_mib: Int
    var uv_cache_max_mib: Int
}

struct DiagnosticsPayload: Decodable {
    struct CPUInfo: Decodable {
        let count: Int?
        let load_avg_1_5_15: [Double]?
        let process_cpu_percent: Double?
    }
    struct GPUInfo: Decodable {
        let metal_available: Bool
        let metal_device: String?
        let gpu_utilization_percent: Double?
        let gpu_utilization_status: String?
        let metal_buffer_allocated_bytes: Int?
        let texturing_backend: String?
    }
    struct MemoryPressure: Decodable {
        let status: String
        let free_percentage: Double?
    }
    struct MemoryInfo: Decodable {
        let process_rss_bytes: Int?
        let system_memory_pressure: MemoryPressure
    }
    struct StorageInfo: Decodable {
        let workspace: String
        let ssd_total_bytes: Int
        let ssd_used_bytes: Int
        let ssd_free_bytes: Int
        let workspace_bytes: Int
        let cache_and_results_bytes: Int
    }
    struct LatestSceneInfo: Decodable {
        let scene_name: String
        let tiles_processed: Int
        let triangles_generated: Int
        let appearance_mode: String?
        let texture_coverage_fraction: Double?
        let missing_coverage_texels: Int?
    }
    struct LatestRegInfo: Decodable {
        let job_id: String?
        let mean_edge_residual_m: Double?
        let reprojection_rmse_px: Double?
        let icp_rmse_m: Double?
    }
    struct ReconstructionInfo: Decodable {
        let frames_processed: Int?
        let latest_scene: LatestSceneInfo?
        let latest_registration: LatestRegInfo?
        let latest_stage_timings_s: [String: Double]?
    }

    let cpu: CPUInfo
    let gpu: GPUInfo
    let memory: MemoryInfo
    let storage: StorageInfo
    let reconstruction: ReconstructionInfo
    let resource_limits: ResourceLimitsPayload?
}

struct NetworkGraphPayload: Decodable {
    struct Node: Identifiable, Decodable {
        let id: String
        let frames: Int?
        let tags: [Int]?
    }
    struct Edge: Identifiable, Decodable {
        var id: String { "\(a)-\(b)" }
        let a: String
        let b: String
        let quality: String?
        let shared_markers: Int?
        let accepted_markers: Int?
        let rejected_markers: Int?
        let registration_residual_m: Double?
        let geometric_conditioning: String?
        let reason: String?
    }
    let nodes: [Node]
    let edges: [Edge]
    let disconnected_sessions: [String]
    let weak_connections: [String]
    let recommendations: [String]
}

struct ValidationMeasurementItem: Identifiable, Decodable {
    let id: String
    let type: String
    let label: String?
    let abs_error_m: Double?
    let signed_error_m: Double?
}

struct ValidationReportSummary: Decodable {
    struct AccuracyStats: Decodable {
        let count: Int
        let mean_absolute_error_m: Double?
        let rmse_m: Double?
        let median_error_m: Double?
        let max_error_m: Double?
        let p95_error_m: Double?
    }
    let independent_accuracy: AccuracyStats
    let epistemic_notice: String
}

struct StudioScanEntry: Identifiable, Decodable {
    var id: String { name }
    let name: String
    let label: String?
    let frames: Int?
    let state: String?
    let has_depth: Bool?
    let tags: [Int]?
    let error: String?
}

struct StudioSceneEntry: Identifiable, Decodable {
    var id: String { name }
    let name: String
    let tiles: Int
    let extendable: Bool?
    let appearance_mode: String?
}

struct ExternalPhotoRecord: Identifiable, Decodable {
    var id: String { frame }
    let frame: String
    let original_file: String
    let rgb_width: Int
    let rgb_height: Int
    let intrinsics_source: String
    let detected_tag_ids: [Int]
    let pose_solved: Bool
    let matched_tag_ids: [Int]?
    let reproj_rmse_px: Double?
    let reason: String?
    let sharpness: Double?
}

struct ExternalPhotoDataset: Identifiable, Decodable {
    var id: String { dataset }
    let dataset: String
    let reference_session: String?
    let photo_count: Int
    let posed_count: Int
    let detected_tag_ids: [Int]
    let available_3d_tag_ids: [Int]?
    let photos: [ExternalPhotoRecord]?
}

@MainActor
final class StudioBackendClient: ObservableObject {
    @Published var diagnostics: DiagnosticsPayload?
    @Published var jobs: [PersistedJob] = []
    @Published var selectedJobLogs: [JobLogEntry] = []
    @Published var networkGraph: NetworkGraphPayload?
    @Published var scans: [StudioScanEntry] = []
    @Published var scenes: [StudioSceneEntry] = []
    @Published var measurements: [ValidationMeasurementItem] = []
    @Published var validationReport: ValidationReportSummary?
    @Published var resourceLimits = ResourceLimitsPayload(
        max_concurrent_jobs: 1,
        metal_memory_policy: "automatic",
        max_worker_memory_mib: 4096,
        uv_cache_max_mib: 256
    )
    @Published var selectedJobID: String?
    @Published var draftMeasurementType: String = "laser_distance"
    @Published var draftMeasurementLabel: String = ""
    @Published var draftMeasurementRef: String = ""
    @Published var draftMeasurementObs: String = ""
    @Published var watchedImportDirs: [String] = []
    @Published var lastImportReport: String = ""
    @Published var externalPhotoDatasets: [ExternalPhotoDataset] = []
    @Published var externalPhotoStatus: String = ""
    @Published var externalPhotoBusy: Bool = false
    @Published var statusMessage: String = ""

    private let baseURL = URL(string: "http://127.0.0.1:8765")!

    private func getJSON<T: Decodable>(_ path: String) async throws -> T {
        let url = baseURL.appendingPathComponent(path.trimmingCharacters(in: CharacterSet(charactersIn: "/")))
        var req = URLRequest(url: url)
        req.timeoutInterval = 5.0
        let (data, resp) = try await URLSession.shared.data(for: req)
        if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
            let detail = String(data: data, encoding: .utf8) ?? "HTTP \(http.statusCode)"
            throw NSError(domain: "StudioAPI", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: detail])
        }
        return try JSONDecoder().decode(T.self, from: data)
    }

    private func postJSON(_ path: String, body: Any? = nil, timeout: TimeInterval = 15.0) async throws -> Data {
        let url = baseURL.appendingPathComponent(path.trimmingCharacters(in: CharacterSet(charactersIn: "/")))
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = timeout
        req.setValue("http://127.0.0.1:8765", forHTTPHeaderField: "Origin")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let body {
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        } else {
            req.httpBody = Data("{}".utf8)
        }
        let (data, resp) = try await URLSession.shared.data(for: req)
        if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
            let detail = String(data: data, encoding: .utf8) ?? "HTTP \(http.statusCode)"
            throw NSError(domain: "StudioAPI", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: detail])
        }
        return data
    }

    func refreshJobsOnly() async {
        do {
            jobs = try await getJSON("api/jobs")
        } catch {
            // Keep UI responsive while backend starts up or is offline.
        }
    }

    func refreshDiagnosticsAndJobs() async {
        do {
            async let d: DiagnosticsPayload = getJSON("api/diagnostics")
            async let j: [PersistedJob] = getJSON("api/jobs")
            let (diagRes, jobsRes) = try await (d, j)
            diagnostics = diagRes
            jobs = jobsRes
            if let rl = diagRes.resource_limits {
                resourceLimits = rl
            }
        } catch {
            statusMessage = "Diagnostics unavailable: \(error.localizedDescription)"
        }
    }

    func refreshWorkspaceCatalog() async {
        do {
            async let s: [StudioScanEntry] = getJSON("api/scans")
            async let sc: [StudioSceneEntry] = getJSON("api/scenes")
            let (sRes, scRes) = try await (s, sc)
            scans = sRes
            scenes = scRes
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func loadLogs(jobID: String) async {
        do {
            selectedJobLogs = try await getJSON("api/jobs/\(jobID)/logs")
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func pauseJob(_ jobID: String) async {
        do {
            _ = try await postJSON("api/jobs/\(jobID)/pause")
            await refreshDiagnosticsAndJobs()
            await loadLogs(jobID: jobID)
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func cancelJob(_ jobID: String) async {
        do {
            _ = try await postJSON("api/jobs/\(jobID)/cancel")
            await refreshDiagnosticsAndJobs()
            await loadLogs(jobID: jobID)
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func killJob(_ jobID: String) async {
        do {
            _ = try await postJSON("api/jobs/\(jobID)/kill")
            await refreshDiagnosticsAndJobs()
            await loadLogs(jobID: jobID)
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func resumeJob(_ jobID: String) async {
        do {
            _ = try await postJSON("api/jobs/\(jobID)/resume")
            await refreshDiagnosticsAndJobs()
            await loadLogs(jobID: jobID)
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func saveResourceLimits() async {
        do {
            let payload: [String: Any] = [
                "max_concurrent_jobs": resourceLimits.max_concurrent_jobs,
                "metal_memory_policy": resourceLimits.metal_memory_policy,
                "max_worker_memory_mib": resourceLimits.max_worker_memory_mib,
                "uv_cache_max_mib": resourceLimits.uv_cache_max_mib,
            ]
            _ = try await postJSON("api/settings/resources", body: payload)
            statusMessage = "Saved resource limits to SQLite store."
            await refreshDiagnosticsAndJobs()
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func refreshNetworkGraph() async {
        do {
            networkGraph = try await getJSON("api/network/graph")
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func refreshValidation() async {
        do {
            measurements = try await getJSON("api/validation/measurements")
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func addMeasurement(type: String, label: String, referenceValue: String, observedValue: String) async {
        do {
            var body: [String: Any] = ["type": type, "label": label.isEmpty ? type : label]
            if type == "surveyed_marker" || type == "independent_checkpoint" {
                let r = referenceValue.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
                let o = observedValue.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
                body["reference_xyz_m"] = r
                body["observed_xyz_m"] = o
            } else if type == "floor_elevation" {
                body["reference_elevation_m"] = Double(referenceValue) ?? 0.0
                body["observed_elevation_m"] = Double(observedValue) ?? 0.0
            } else if type == "laser_distance" {
                body["measured_distance_m"] = Double(referenceValue) ?? 0.0
                body["reconstructed_value_m"] = Double(observedValue) ?? 0.0
            } else if type == "scale_bar" {
                body["reference_length_m"] = Double(referenceValue) ?? 0.0
                body["reconstructed_value_m"] = Double(observedValue) ?? 0.0
            } else {
                body["measured_dimension_m"] = Double(referenceValue) ?? 0.0
                body["reconstructed_value_m"] = Double(observedValue) ?? 0.0
            }
            _ = try await postJSON("api/validation/measurements", body: body)
            await refreshValidation()
            await generateValidationReport()
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func generateValidationReport() async {
        do {
            let data = try await postJSON("api/validation/report", body: [:])
            validationReport = try JSONDecoder().decode(ValidationReportSummary.self, from: data)
        } catch {
            statusMessage = error.localizedDescription
        }
    }

    func batchImportCaptures(urls: [URL]) async {
        let paths = urls.map { $0.path }
        guard !paths.isEmpty else { return }
        do {
            let data = try await postJSON("api/imports/batch", body: ["paths": paths])
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                let imp = (obj["imported"] as? [Any])?.count ?? 0
                let dup = (obj["duplicates"] as? [Any])?.count ?? 0
                let inc = (obj["incomplete"] as? [Any])?.count ?? 0
                let err = (obj["errors"] as? [Any])?.count ?? 0
                lastImportReport = "Batch import: \(imp) imported, \(dup) duplicates, \(inc) incomplete, \(err) errors."
            }
            await refreshWorkspaceCatalog()
        } catch {
            lastImportReport = "Import failed: \(error.localizedDescription)"
        }
    }

    func refreshWatchedImportDirs() async {
        struct Reply: Decodable { let watched_dirs: [String] }
        if let rep: Reply = try? await getJSON("api/imports/watched") {
            watchedImportDirs = rep.watched_dirs
        }
    }

    func scanWatchedImportDirs() async {
        do {
            let data = try await postJSON("api/imports/scan")
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                let imp = (obj["imported"] as? [Any])?.count ?? 0
                let scanned = obj["candidates_scanned"] as? Int ?? 0
                lastImportReport = "Watched scan (\(scanned) candidates): \(imp) imported."
            }
            await refreshWorkspaceCatalog()
        } catch {
            lastImportReport = error.localizedDescription
        }
    }

    func refreshExternalPhotoDatasets() async {
        struct Reply: Decodable { let datasets: [ExternalPhotoDataset] }
        do {
            let rep: Reply = try await getJSON("api/external-photos")
            externalPhotoDatasets = rep.datasets
        } catch {
            externalPhotoStatus = error.localizedDescription
        }
    }

    func importExternalPhotos(
        urls: [URL],
        datasetName: String,
        referenceSession: String?,
        fovDeg: Double
    ) async {
        let paths = urls.map { $0.path }
        guard !paths.isEmpty else { return }
        externalPhotoBusy = true
        defer { externalPhotoBusy = false }
        do {
            var body: [String: Any] = [
                "dataset_name": datasetName,
                "paths": paths,
                "fov_deg": fovDeg,
            ]
            if let ref = referenceSession, !ref.isEmpty {
                body["reference_session"] = ref
            }
            let data = try await postJSON("api/external-photos/import", body: body, timeout: 180.0)
            let ds = try JSONDecoder().decode(ExternalPhotoDataset.self, from: data)
            externalPhotoStatus = "Imported \(ds.photo_count) photos ('\(ds.dataset)'): detected tag36h11 IDs \(ds.detected_tag_ids), solved metric poses: \(ds.posed_count)/\(ds.photo_count)."
            await refreshExternalPhotoDatasets()
        } catch {
            externalPhotoStatus = "External photo import failed: \(error.localizedDescription)"
        }
    }

    func redetectExternalTags(dataset: String, referenceSession: String?) async {
        externalPhotoBusy = true
        defer { externalPhotoBusy = false }
        do {
            var body: [String: Any] = [:]
            if let ref = referenceSession, !ref.isEmpty {
                body["reference_session"] = ref
            }
            let data = try await postJSON("api/external-photos/\(dataset)/detect-tags", body: body, timeout: 120.0)
            let ds = try JSONDecoder().decode(ExternalPhotoDataset.self, from: data)
            externalPhotoStatus = "AprilTag 36h11 re-check for '\(ds.dataset)': tags \(ds.detected_tag_ids), posed \(ds.posed_count)/\(ds.photo_count)."
            await refreshExternalPhotoDatasets()
        } catch {
            externalPhotoStatus = "AprilTag detection failed: \(error.localizedDescription)"
        }
    }

    func bakeExternalPhotoTextures(
        dataset: String,
        targetScene: String,
        outputScene: String,
        atlasSize: Int,
        tagMaskMode: String,
        whiteBalance: Bool,
        harmonize: Bool,
        multiBand: Bool
    ) async {
        externalPhotoBusy = true
        defer { externalPhotoBusy = false }
        do {
            let body: [String: Any] = [
                "target_scene": targetScene,
                "output_scene": outputScene,
                "atlas_size": atlasSize,
                "tag_mask_mode": tagMaskMode,
                "white_balance": whiteBalance,
                "harmonize": harmonize,
                "multi_band": multiBand,
            ]
            let data = try await postJSON("api/external-photos/\(dataset)/bake-texture", body: body, timeout: 300.0)
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                let cov = obj["texture_coverage_fraction"] as? Double ?? 0.0
                let tp = obj["texels_per_m2"] as? Double ?? 0.0
                let used = obj["posed_external_photos"] as? Int ?? 0
                externalPhotoStatus = String(
                    format: "Baked scene '%@' from %d posed external photos (coverage %.1f%%, %.0f texels/m²).",
                    outputScene, used, cov * 100.0, tp
                )
            }
            await refreshWorkspaceCatalog()
        } catch {
            externalPhotoStatus = "Texture baking failed: \(error.localizedDescription)"
        }
    }

    func fetchPreviewPoints(scanName: String) async throws -> [(pos: SIMD3<Float>, color: SIMD3<Float>)] {
        let url = baseURL.appendingPathComponent("api/scans/\(scanName)/preview")
        let (data, resp) = try await URLSession.shared.data(from: url)
        if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
            throw NSError(domain: "StudioAPI", code: http.statusCode)
        }
        guard data.count % 15 == 0 else { return [] }
        let count = data.count / 15
        var pts: [(SIMD3<Float>, SIMD3<Float>)] = []
        pts.reserveCapacity(count)
        data.withUnsafeBytes { raw in
            for i in 0..<count {
                let off = i * 15
                let x = raw.loadUnaligned(fromByteOffset: off, as: Float.self)
                let y = raw.loadUnaligned(fromByteOffset: off + 4, as: Float.self)
                let z = raw.loadUnaligned(fromByteOffset: off + 8, as: Float.self)
                if !x.isFinite || !y.isFinite || !z.isFinite { continue }
                let r = Float(raw.loadUnaligned(fromByteOffset: off + 12, as: UInt8.self)) / 255.0
                let g = Float(raw.loadUnaligned(fromByteOffset: off + 13, as: UInt8.self)) / 255.0
                let b = Float(raw.loadUnaligned(fromByteOffset: off + 14, as: UInt8.self)) / 255.0
                pts.append((SIMD3<Float>(x, y, z), SIMD3<Float>(r, g, b)))
            }
        }
        return pts
    }
}
