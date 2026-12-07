import SwiftUI
import UniformTypeIdentifiers

struct CaptureSettingsView: View {
    @ObservedObject var capture: CaptureController
    @Binding var label: String
    @Environment(\.dismiss) private var dismiss

    @State private var draft: CaptureSettings = .default
    @State private var validationMessage: String?
    @State private var showDuplicateSheet = false
    @State private var duplicateName = ""
    @State private var showRenameSheet = false
    @State private var renameText = ""
    @State private var showExportSheet = false
    @State private var exportJSON = ""
    @State private var showImportAlert = false
    @State private var importJSON = ""
    @State private var showFileImporter = false

    private var locked: Bool { capture.active || capture.finishing }

    var body: some View {
        NavigationStack {
            Form {
                if let validationMessage {
                    Section {
                        Text(validationMessage)
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }

                Section("Session & Profile") {
                    TextField("Room / section", text: $label)
                    Picker("Active profile", selection: Binding(
                        get: { capture.activeProfile.id },
                        set: { id in
                            capture.selectProfile(id: id)
                            draft = capture.settings
                            validationMessage = nil
                        }
                    )) {
                        ForEach(capture.profiles) { profile in
                            Text(profile.name).tag(profile.id)
                        }
                    }
                    Text(capture.activeProfile.preset.summary)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    if let notice = draft.reconstruction.detailAccuracyNotice {
                        Text(notice)
                            .font(.caption2)
                            .foregroundStyle(.yellow)
                    }
                    Picker("Sampling mode", selection: $draft.samplingMode) {
                        ForEach(CapturePolicy.Mode.allCases) { mode in
                            Text(mode.rawValue.capitalized).tag(mode)
                        }
                    }
                    HStack(spacing: 10) {
                        Button("Duplicate") {
                            duplicateName = "\(capture.activeProfile.name) Copy"
                            showDuplicateSheet = true
                        }
                        if !capture.activeProfile.isBuiltIn {
                            Button("Rename") {
                                renameText = capture.activeProfile.name
                                showRenameSheet = true
                            }
                            Button("Delete", role: .destructive) {
                                capture.deleteProfile(id: capture.activeProfile.id)
                                draft = capture.settings
                            }
                        }
                        Spacer()
                        Button("Reset") {
                            capture.resetActiveProfileToDefault()
                            draft = capture.settings
                            validationMessage = nil
                        }
                    }
                    .font(.caption)
                    HStack(spacing: 12) {
                        Button("Export JSON") {
                            if let json = capture.exportActiveProfileJSON() {
                                exportJSON = json
                                showExportSheet = true
                            }
                        }
                        Button("Import File…") {
                            showFileImporter = true
                        }
                        Button("Paste JSON…") {
                            importJSON = ""
                            showImportAlert = true
                        }
                    }
                    .font(.caption)
                }
                .disabled(locked)

                Section("Camera") {
                    Picker("RGB quality", selection: $draft.camera.rgbRecordingQuality) {
                        ForEach(CameraCaptureSettings.RGBRecordingQuality.allCases) { q in
                            Text(q.displayName).tag(q)
                        }
                    }
                    SliderRow(title: "JPEG quality", value: $draft.camera.jpegCompressionQuality, range: 0.50...1.0, step: 0.02, format: "%.2f")
                    SliderRow(title: "Min sharpness", value: $draft.camera.minimumImageSharpness, range: 0.5...30.0, step: 0.5, format: "%.1f")
                    SliderRow(title: "Min interval (ms)", value: $draft.camera.minimumFrameIntervalMs, range: 50...2000, step: 25, format: "%.0f ms")
                    SliderRow(title: "Translation (mm)", value: $draft.camera.translationThresholdMm, range: 5...250, step: 5, format: "%.0f mm")
                    SliderRow(title: "Rotation (deg)", value: $draft.camera.rotationThresholdDeg, range: 1...30, step: 0.5, format: "%.1f°")
                    SliderRow(title: "Max speed (m/s)", value: $draft.camera.maximumSpeedMps, range: 0.05...1.5, step: 0.05, format: "%.2f m/s")
                    SliderRow(title: "Max angular (deg/s)", value: $draft.camera.maximumAngularSpeedDegPerSec, range: 5...120, step: 5, format: "%.0f°/s")
                    SliderRow(title: "Stationary refresh (s)", value: $draft.camera.stationaryFrameIntervalSec, range: 0.25...5.0, step: 0.25, format: "%.2f s")
                    SliderRow(title: "Max rate (Hz)", value: $draft.camera.maximumCaptureFrameRateHz, range: 1...30, step: 1, format: "%.0f Hz")
                    Toggle("Motion blur rejection", isOn: $draft.camera.motionBlurRejection)
                    Toggle("Exposure consistency diagnostics", isOn: $draft.camera.exposureConsistencyDiagnostics)
                    Toggle("High-resolution format (where supported)", isOn: $draft.camera.highResolutionPhotoCapture)
                }
                .disabled(locked)

                Section("LiDAR (Raw measurements preserved)") {
                    Picker("Min confidence", selection: $draft.lidar.minimumConfidence) {
                        Text("0 (Low+)").tag(0)
                        Text("1 (Medium+)").tag(1)
                        Text("2 (High)").tag(2)
                    }
                    SliderRow(title: "Min depth (m)", value: $draft.lidar.minimumDepthM, range: 0.10...1.5, step: 0.05, format: "%.2f m")
                    SliderRow(title: "Max depth (m)", value: $draft.lidar.maximumDepthM, range: 1.0...8.0, step: 0.25, format: "%.2f m")
                    Toggle("Record raw depth", isOn: $draft.lidar.recordRawDepth)
                    Toggle("Record smoothed depth", isOn: $draft.lidar.recordSmoothedDepth)
                    Toggle("Discontinuity filter (derived preview only)", isOn: $draft.lidar.depthDiscontinuityRejection)
                }
                .disabled(locked)

                Section("Capture Management") {
                    Text("Storage segmentation rolls directories without resetting ARKit tracking.")
                        .font(.caption2).foregroundStyle(.secondary)
                    SliderRow(title: "Max segment duration (s)", value: $draft.management.maximumSegmentDurationSec, range: 30...600, step: 15, format: "%.0f s")
                    Stepper("Max frames/segment: \(draft.management.maximumFramesPerSegment)",
                            value: $draft.management.maximumFramesPerSegment, in: 30...1000, step: 30)
                    Toggle("Session time limit", isOn: Binding(
                        get: { draft.management.independentSessionDurationLimitSec != nil },
                        set: { draft.management.independentSessionDurationLimitSec = $0 ? 300 : nil }
                    ))
                    if let limit = draft.management.independentSessionDurationLimitSec {
                        SliderRow(
                            title: "Session limit (s)",
                            value: Binding(
                                get: { limit },
                                set: { draft.management.independentSessionDurationLimitSec = $0 }
                            ),
                            range: 30...3600, step: 30, format: "%.0f s"
                        )
                    }
                    Stepper("Min free storage: \(draft.management.minimumAvailableStorageMiB) MiB",
                            value: $draft.management.minimumAvailableStorageMiB, in: 128...8192, step: 128)
                    Picker("Thermal policy", selection: $draft.management.thermalManagementPolicy) {
                        ForEach(CaptureManagementSettings.ThermalPolicy.allCases) { p in
                            Text(p.displayName).tag(p)
                        }
                    }
                    Toggle("Automatic thermal slowdown", isOn: $draft.management.automaticRecordingSlowdown)
                    Toggle("Safe recording termination", isOn: $draft.management.safeRecordingTermination)
                    Toggle("Capture quality warnings", isOn: $draft.management.captureQualityWarnings)
                    if let est = capture.estimatedRemainingTimeText {
                        Text("Estimated recording capacity: \(est)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .disabled(locked)

                Section("Reconstruction & Device Hints") {
                    SliderRow(title: "Reconstruction voxel (mm)", value: $draft.reconstruction.voxelSizeMm, range: 3...80, step: 1, format: "%.0f mm")
                    Picker("Texture atlas", selection: $draft.reconstruction.textureAtlasSize) {
                        ForEach(ReconstructionProfile.validAtlasSizes, id: \.self) { size in
                            Text("\(size) px").tag(size)
                        }
                    }
                    Stepper("Reconstruction frame step: \(draft.reconstruction.frameStep)",
                            value: $draft.reconstruction.frameStep, in: 1...10)
                    Picker("Device performance", selection: Binding(
                        get: { draft.performance.level },
                        set: { draft.performance = .forLevel($0) }
                    )) {
                        ForEach(DevicePerformanceProfile.Level.allCases) { lvl in
                            Text(lvl.displayName).tag(lvl)
                        }
                    }
                }
                .disabled(locked)

                Section("AprilTag 36h11") {
                    Picker("Detection quality", selection: $draft.aprilTag.detectionQuality) {
                        ForEach(AprilTagDetectionSettings.DetectionQuality.allCases) { q in
                            Text(q.displayName).tag(q)
                        }
                    }
                    SliderRow(title: "Preview frequency (Hz)", value: $draft.aprilTag.detectionFrequencyHz, range: 0.5...10.0, step: 0.5, format: "%.1f Hz")
                    SliderRow(title: "Min decision margin", value: $draft.aprilTag.minimumDecisionMargin, range: 0...100, step: 2, format: "%.0f")
                    Stepper("Max Hamming distance: \(draft.aprilTag.maximumHammingDistance)",
                            value: $draft.aprilTag.maximumHammingDistance, in: 0...2)
                    Stepper("Min observations: \(draft.aprilTag.minimumObservationCount)",
                            value: $draft.aprilTag.minimumObservationCount, in: 1...12)
                    SliderRow(title: "Min baseline (m)", value: $draft.aprilTag.minimumCameraBaselineM, range: 0.04...1.0, step: 0.02, format: "%.2f m")
                    Toggle("Automatic marker readiness", isOn: $draft.aprilTag.automaticMarkerReadiness)
                    Toggle("Adaptive decimation switching", isOn: $draft.aprilTag.adaptiveModeSwitching)
                    Toggle("Expected marker size", isOn: Binding(
                        get: { draft.aprilTag.expectedMarkerSizeM != nil },
                        set: { draft.aprilTag.expectedMarkerSizeM = $0 ? 0.16 : nil }
                    ))
                    if let size = draft.aprilTag.expectedMarkerSizeM {
                        SliderRow(
                            title: "Expected size (m)",
                            value: Binding(
                                get: { size },
                                set: { draft.aprilTag.expectedMarkerSizeM = $0 }
                            ),
                            range: 0.03...1.0, step: 0.01, format: "%.2f m"
                        )
                    }
                }
                .disabled(locked)

                Section("Live Session Diagnostics") {
                    Text(capture.status)
                    Text("Frames: \(capture.frames) | Segment: \(capture.segmentNumber)")
                    Text("\(capture.tracking) • \(capture.guidance)")
                    Text("Low-detail skips: \(capture.blurredFrames)")
                    Text("AprilTag: " + (capture.visibleTags.isEmpty ? "None" : capture.visibleTags.map(String.init).joined(separator: ", ")) + " | Total: " + String(capture.seenTags.count))
                    Text("Baseline-ready tags: \(capture.baselineReadyTags) | ≥min frames: \(capture.tagCounts.values.filter { $0 >= draft.aprilTag.minimumObservationCount }.count)")
                    Text("Active AprilTag profile: \(capture.activeTagProfile.displayName)")
                        .font(.caption2).foregroundStyle(.secondary)
                    if !capture.markerStatuses.isEmpty {
                        ForEach(capture.markerStatuses.keys.sorted(), id: \.self) { id in
                            let st = capture.markerStatuses[id]?.rawValue ?? "Not detected"
                            let cnt = capture.tagCounts[id, default: 0]
                            Text("Tag #\(id): \(st) (\(cnt) views)")
                                .font(.caption2)
                                .foregroundStyle(st == TagReadinessTracker.MarkerStatus.readyForRegistration.rawValue ? .green : .secondary)
                        }
                    }
                    if !capture.qualityWarnings.isEmpty {
                        ForEach(capture.qualityWarnings, id: \.self) { warning in
                            Text(warning).font(.caption2).foregroundStyle(.orange)
                        }
                    }
                }
            }
            .navigationTitle("Capture Settings")
            .navigationBarTitleDisplayMode(.inline)
            .onAppear {
                draft = capture.settings
                capture.refreshStorageEstimate()
            }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Apply") {
                        if let err = capture.applySettings(draft) {
                            validationMessage = err
                        } else {
                            validationMessage = nil
                            dismiss()
                        }
                    }
                    .disabled(locked)
                }
            }
            .alert("Duplicate Profile", isPresented: $showDuplicateSheet) {
                TextField("Profile name", text: $duplicateName)
                Button("Create") {
                    if let err = capture.duplicateActiveProfile(named: duplicateName) {
                        validationMessage = err
                    } else {
                        draft = capture.settings
                        validationMessage = nil
                    }
                }
                Button("Cancel", role: .cancel) {}
            }
            .alert("Rename Profile", isPresented: $showRenameSheet) {
                TextField("Profile name", text: $renameText)
                Button("Save") {
                    if let err = capture.renameActiveProfile(to: renameText) {
                        validationMessage = err
                    } else {
                        draft = capture.settings
                        validationMessage = nil
                    }
                }
                Button("Cancel", role: .cancel) {}
            }
            .alert("Import Profile JSON", isPresented: $showImportAlert) {
                TextField("Paste profile JSON", text: $importJSON)
                Button("Import") {
                    if let data = importJSON.data(using: .utf8),
                       let err = capture.importProfile(data: data) {
                        validationMessage = err
                    } else {
                        draft = capture.settings
                        validationMessage = nil
                    }
                }
                Button("Cancel", role: .cancel) {}
            }
            .sheet(isPresented: $showExportSheet) {
                NavigationStack {
                    ScrollView {
                        Text(exportJSON)
                            .font(.system(.caption2, design: .monospaced))
                            .textSelection(.enabled)
                            .padding()
                    }
                    .navigationTitle("Exported Profile JSON")
                    .toolbar {
                        ToolbarItem(placement: .confirmationAction) {
                            Button("Done") { showExportSheet = false }
                        }
                    }
                }
            }
            .fileImporter(isPresented: $showFileImporter, allowedContentTypes: [.json]) { result in
                switch result {
                case .success(let url):
                    let scoped = url.startAccessingSecurityScopedResource()
                    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                    if let data = try? Data(contentsOf: url) {
                        if let err = capture.importProfile(data: data) {
                            validationMessage = err
                        } else {
                            draft = capture.settings
                            validationMessage = nil
                        }
                    } else {
                        validationMessage = "Could not read selected JSON file."
                    }
                case .failure(let error):
                    validationMessage = error.localizedDescription
                }
            }
        }
    }
}

private struct SliderRow: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let step: Double
    let format: String

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                Spacer()
                Text(String(format: format, value))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Slider(value: $value, in: range, step: step)
        }
    }
}
