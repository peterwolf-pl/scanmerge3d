import SwiftUI
import ARKit

struct ObjectPhotoView: View {
    @ObservedObject var capture: ObjectPhotoCapture
    @ObservedObject var transfer: AutoTransferManager
    var onOpenTransfer: (() -> Void)? = nil
    @State private var label = ""
    @State private var exportURL: URL?
    private var targetPreview: CoverageProgress.Preview {
        CoverageProgress.Preview(amber: capture.target.map { [SIMD3<Float>($0)] } ?? [])
    }

    var body: some View {
        GeometryReader { proxy in
            let wide = proxy.size.width > proxy.size.height
            let layout = wide ? AnyLayout(HStackLayout()) : AnyLayout(VStackLayout())
            layout {
                CameraPreview(session: capture.session, coverage: targetPreview)
                    .overlay { if capture.active { Image(systemName: "plus").shadow(radius: 2).accessibilityHidden(true) } }
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                VStack(alignment: .leading, spacing: 6) {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 6) {
                            if !capture.active && !capture.busy {
                                TextField("Object name or inventory ID", text: $label).textFieldStyle(.roundedBorder)
                            } else { Text(label).font(.headline) }
                            Text(capture.status).foregroundStyle(.secondary)
                            if capture.active {
                                Text(capture.normal ? (capture.highResolution ? "Ready · ARKit still" : "Ready · ARKit video-frame photo") : "Waiting for normal tracking — light the scene and move slowly.")
                                if capture.offerVideoFallback {
                                    Button("Use video-frame photos instead") { capture.useVideoFrames() }
                                }
                                if capture.target == nil || capture.saved == 0 {
                                    Button(capture.target == nil ? "Lock guide point at crosshair" : "Re-aim guide point") { capture.lockTarget() }
                                        .disabled(!capture.normal || capture.busy)
                                }
                                if capture.target != nil { Text(capture.orbit.summary).monospacedDigit() }
                            }
                            if capture.active || capture.savedURL != nil {
                                Text("\(capture.saved) photos · Mac worker needs ≥20. Viewpoint counts do not measure visible surface area.")
                            }
                            if !capture.active {
                                Text("Circle at low, level and high angles where accessible. Keep clear of the object; use diffuse light, not coatings.")
                                Text("Mac sync: \(transfer.status)\(transfer.pendingFolders.isEmpty ? "" : " (\(transfer.pendingFolders.count) pending)")")
                                    .foregroundStyle(.secondary)
                                HStack {
                                    if let url = capture.savedURL {
                                        Button("Export a copy…") { exportURL = url }
                                    }
                                    if let onOpenTransfer {
                                        Button("Transfer queue (\(transfer.pendingFolders.count))") { onOpenTransfer() }
                                    }
                                }
                                Text("Offline takes stay on iPhone in Documents/ObjectSets and auto-sync to Mac when reachable (or copy via USB Files).")
                            }
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }.font(.caption)
                    HStack {
                        if capture.active {
                            Button(capture.busy ? "Saving…" : "Take photo") { capture.shutter() }
                                .buttonStyle(.borderedProminent).disabled(!capture.normal || capture.busy)
                            Button("Finish") { capture.stop("operator") }.buttonStyle(.bordered)
                        } else {
                            Button(capture.busy ? "Finishing…" : "Start object take") { capture.start(label: label) }
                                .buttonStyle(.borderedProminent)
                                .disabled(label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !ARWorldTrackingConfiguration.isSupported || capture.busy)
                        }
                    }
                }.frame(width: wide ? min(340, proxy.size.width * 0.46) : nil, height: wide ? nil : proxy.size.height * 0.43)
            }.padding(8)
        }
        .sheet(isPresented: Binding(get: { exportURL != nil }, set: { if !$0 { exportURL = nil } })) {
            if let url = exportURL { TakeExportPicker(url: url).ignoresSafeArea() }
        }
    }
}

private struct TakeExportPicker: UIViewControllerRepresentable {
    let url: URL
    func makeUIViewController(context: Context) -> UIDocumentPickerViewController {
        UIDocumentPickerViewController(forExporting: [url], asCopy: true)
    }
    func updateUIViewController(_ controller: UIDocumentPickerViewController, context: Context) {}
}
