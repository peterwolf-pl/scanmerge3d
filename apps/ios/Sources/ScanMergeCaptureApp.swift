import SwiftUI
import ARKit
import SceneKit
import UIKit

@main
struct ScanMergeCaptureApp: App {
    var body: some Scene {
        WindowGroup { CaptureView() }
    }
}

struct CameraPreview: UIViewRepresentable {
    let session: ARSession
    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.automaticallyUpdatesLighting = false
        return view
    }
    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

struct CaptureView: View {
    @StateObject private var capture = CaptureController()
    @State private var label = "Room 01"
    @State private var showTransfer = false
    @Environment(\.scenePhase) private var scenePhase
    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Text("SCANMERGE 3D").font(.headline)
                Spacer()
                Text(capture.lidarAvailable ? "LiDAR" : "RGB ONLY")
                    .font(.caption.monospaced())
            }
            CameraPreview(session: capture.session)
                .clipShape(RoundedRectangle(cornerRadius: 10))
            Picker("Capture mode", selection: $capture.mode) {
                ForEach(CapturePolicy.Mode.allCases) { mode in Text(mode.rawValue.capitalized).tag(mode) }
            }.pickerStyle(.segmented).disabled(capture.active || capture.finishing)
            TextField("Room / object", text: $label)
                .textFieldStyle(.roundedBorder)
                .disabled(capture.active || capture.finishing)
            HStack {
                Text("Frames: \(capture.frames) | Segment: \(capture.segmentNumber)")
                Spacer()
                Text(capture.tracking)
            }.font(.caption.monospaced())
            Text("AprilTag: " + (capture.visibleTags.isEmpty ? "None" : capture.visibleTags.map(String.init).joined(separator: ", ")) + " | Total: " + String(capture.seenTags.count))
                .font(.caption.monospaced()).lineLimit(2)
            Text(capture.guidance + " | Low-detail skips: " + String(capture.blurredFrames))
                .font(.caption).foregroundStyle(.yellow)
            if capture.lidarAvailable {
                SurfaceCoverageView(cells: capture.observedFloorCells)
                    .frame(height: 76)
                Text("Observed 25 cm cells: " + String(capture.coveredCells) + (capture.coverageCapped ? " (cap)" : ""))
                    .font(.caption2)
            }
            Text("Baseline-ready tags (≥3 views & ≥12 cm): \(capture.baselineReadyTags) | ≥3 frames: \(capture.tagCounts.values.filter { $0 >= 3 }.count)")
                .font(.caption2)
            Text(capture.status).font(.caption)
                .frame(maxWidth: .infinity, alignment: .leading)
            HStack {
                Button("New scan") { capture.start(label: label) }
                    .buttonStyle(.borderedProminent)
                    .disabled(capture.active || capture.finishing || !capture.supported)
                Button("Finish") { capture.stop(reason: "operator") }
                    .buttonStyle(.bordered)
                    .disabled(!capture.active)
            }
            Button("Transfer to Mac") { showTransfer = true }
                .buttonStyle(.bordered)
                .disabled(capture.active || capture.finishing)
            Text("Export in Files → On My iPhone → ScanMergeCapture. Keep every session independent.")
                .font(.caption2).foregroundStyle(.secondary)
        }
        .padding()
        .sheet(isPresented: $showTransfer) { TransferView() }
        .preferredColorScheme(.dark)
        .onChange(of: scenePhase) { _, phase in
            if phase != .active { capture.stop(reason: "app inactive") }
        }
    }
}
