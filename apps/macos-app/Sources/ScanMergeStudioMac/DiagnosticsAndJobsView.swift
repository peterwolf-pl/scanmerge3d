import SwiftUI

struct DiagnosticsAndJobsView: View {
    @ObservedObject var client: StudioBackendClient

    private func formatBytes(_ bytes: Int?) -> String {
        guard let bytes else { return "Unavailable" }
        let mib = Double(bytes) / (1024.0 * 1024.0)
        if mib >= 1024.0 {
            return String(format: "%.2f GiB", mib / 1024.0)
        }
        return String(format: "%.1f MiB", mib)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text("System Diagnostics & Persistent Job Manager")
                        .font(.title3.bold())
                    Spacer()
                    Button("Refresh Metrics & Queue") {
                        Task { await client.refreshDiagnosticsAndJobs() }
                    }
                }

                Text("All values are sampled directly from the host, SQLite store, and completed tiles; unavailable telemetry is marked explicitly.")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                if let d = client.diagnostics {
                    GroupBox("Host, Metal GPU & Storage Telemetry") {
                        Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 6) {
                            GridRow {
                                Text("CPU Usage:").foregroundStyle(.secondary)
                                Text(d.cpu.process_cpu_percent.map { String(format: "%.1f %%", $0) } ?? "Unavailable")
                                Text("CPU Load Avg:").foregroundStyle(.secondary)
                                Text(d.cpu.load_avg_1_5_15.map { $0.map { String(format: "%.2f", $0) }.joined(separator: " / ") } ?? "Unavailable")
                            }
                            GridRow {
                                Text("GPU Usage:").foregroundStyle(.secondary)
                                Text(d.gpu.gpu_utilization_percent.map { String(format: "%.1f %%", $0) } ?? "Unavailable")
                                    .help(d.gpu.gpu_utilization_status ?? "")
                                Text("Metal Device:").foregroundStyle(.secondary)
                                Text(d.gpu.metal_device ?? "Unavailable")
                            }
                            GridRow {
                                Text("Process RSS:").foregroundStyle(.secondary)
                                Text(formatBytes(d.memory.process_rss_bytes))
                                Text("Memory Pressure:").foregroundStyle(.secondary)
                                Text("\(d.memory.system_memory_pressure.status.capitalized)" + (d.memory.system_memory_pressure.free_percentage.map { String(format: " (%.0f%% free)", $0) } ?? ""))
                            }
                            GridRow {
                                Text("Metal Buffers:").foregroundStyle(.secondary)
                                Text(formatBytes(d.gpu.metal_buffer_allocated_bytes))
                                Text("SSD Free / Used:").foregroundStyle(.secondary)
                                Text("\(formatBytes(d.storage.ssd_free_bytes)) / \(formatBytes(d.storage.ssd_used_bytes))")
                            }
                            GridRow {
                                Text("Workspace / Cache:").foregroundStyle(.secondary)
                                Text("\(formatBytes(d.storage.workspace_bytes)) / \(formatBytes(d.storage.cache_and_results_bytes))")
                                Text("Texture Backend:").foregroundStyle(.secondary)
                                Text(d.gpu.texturing_backend ?? "Unavailable")
                            }
                        }
                        .font(.caption.monospacedDigit())
                        .padding(4)
                    }

                    GroupBox("Pipeline Reconstruction & Registration Telemetry") {
                        let sc = d.reconstruction.latest_scene
                        let reg = d.reconstruction.latest_registration
                        Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 6) {
                            GridRow {
                                Text("Frames Processed:").foregroundStyle(.secondary)
                                Text(d.reconstruction.frames_processed.map(String.init) ?? "Unavailable")
                                Text("Tiles Processed:").foregroundStyle(.secondary)
                                Text(sc.map { "\($0.tiles_processed) (\($0.scene_name))" } ?? "Unavailable")
                            }
                            GridRow {
                                Text("Triangles Generated:").foregroundStyle(.secondary)
                                Text(sc.map { "\($0.triangles_generated)" } ?? "Unavailable")
                                Text("Texture Coverage:").foregroundStyle(.secondary)
                                Text(sc?.texture_coverage_fraction.map { String(format: "%.1f %%", $0 * 100.0) } ?? "Unavailable")
                            }
                            GridRow {
                                Text("Registration Residual:").foregroundStyle(.secondary)
                                Text(reg?.mean_edge_residual_m.map { String(format: "%.2f mm", $0 * 1000.0) } ?? "Unavailable")
                                Text("Reprojection RMSE:").foregroundStyle(.secondary)
                                Text(reg?.reprojection_rmse_px.map { String(format: "%.3f px", $0) } ?? "Unavailable")
                            }
                        }
                        .font(.caption.monospacedDigit())
                        .padding(4)

                        if let timings = d.reconstruction.latest_stage_timings_s, !timings.isEmpty {
                            Divider()
                            Text("Latest Job Stage Durations (s)").font(.caption.bold())
                            ForEach(timings.sorted(by: { $0.key < $1.key }), id: \.key) { stage, secs in
                                HStack {
                                    Text(stage).font(.caption)
                                    Spacer()
                                    Text(String(format: "%.2f s", secs)).font(.caption.monospacedDigit())
                                }
                            }
                        }
                    }
                } else {
                    Text("Studio server offline or awaiting telemetry sample.").font(.caption).foregroundStyle(.secondary)
                }

                GroupBox("Persistent SQLite Job Queue & Recovery") {
                    if client.jobs.isEmpty {
                        Text("No persistent jobs recorded yet.").font(.caption).foregroundStyle(.secondary).padding(6)
                    } else {
                        ForEach(client.jobs) { job in
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    Text(String(job.id.prefix(8)))
                                        .font(.caption.monospaced())
                                    Text(job.kind ?? "job")
                                        .font(.caption.bold())
                                    if let sc = job.scene_name {
                                        Text("(\(sc))").font(.caption).foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    Text(job.state.uppercased())
                                        .font(.caption2.bold())
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(stateColor(job.state).opacity(0.2))
                                        .foregroundStyle(stateColor(job.state))
                                        .clipShape(Capsule())
                                }
                                Text("\(job.stage) (\(Int((job.progress ?? 0.0) * 100))%)")
                                    .font(.caption)
                                if job.state == "running" || job.state == "queued" {
                                    ProgressView(value: min(max(job.progress ?? 0.0, 0.0), 1.0))
                                        .progressViewStyle(.linear)
                                }
                                HStack(spacing: 8) {
                                    if job.state == "running" || job.state == "queued" {
                                        if job.kind == "reconstruct" {
                                            Button("Pause") { Task { await client.pauseJob(job.id) } }
                                                .buttonStyle(.bordered)
                                        }
                                        Button("Cancel") { Task { await client.cancelJob(job.id) } }
                                            .buttonStyle(.bordered)
                                        Button("Kill", role: .destructive) { Task { await client.killJob(job.id) } }
                                            .buttonStyle(.borderedProminent)
                                            .tint(.red)
                                    }
                                    if job.resumable == true {
                                        Button("Resume") { Task { await client.resumeJob(job.id) } }
                                            .buttonStyle(.borderedProminent)
                                    }
                                    Button("Logs") {
                                        client.selectedJobID = job.id
                                        Task { await client.loadLogs(jobID: job.id) }
                                    }
                                    .buttonStyle(.bordered)
                                    if let tc = job.tile_checkpoints?["completed_tiles"] {
                                        Text("Tiles ckpt: \(tc)").font(.caption2).foregroundStyle(.secondary)
                                    }
                                    if let txc = job.texture_checkpoints?["blocks_cached"] {
                                        Text("UV blocks ckpt: \(txc)").font(.caption2).foregroundStyle(.secondary)
                                    }
                                }
                                if let err = job.error, !err.isEmpty {
                                    Text(err).font(.caption2).foregroundStyle(.red)
                                }
                            }
                            .padding(.vertical, 6)
                            Divider()
                        }
                    }
                }

                if let jid = client.selectedJobID {
                    GroupBox("Job Logs (\(jid.prefix(8)))") {
                        ScrollView {
                            VStack(alignment: .leading, spacing: 2) {
                                ForEach(client.selectedJobLogs) { entry in
                                    Text("[\(entry.level)] \(entry.message)")
                                        .font(.caption2.monospaced())
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                }
                            }
                        }
                        .frame(maxHeight: 160)
                    }
                }
            }
            .padding()
        }
        .task { await client.refreshDiagnosticsAndJobs() }
    }

    private func stateColor(_ state: String) -> Color {
        switch state {
        case "complete": return .green
        case "failed", "cancelled": return .red
        case "paused": return .orange
        case "running", "queued": return .blue
        default: return .secondary
        }
    }
}
