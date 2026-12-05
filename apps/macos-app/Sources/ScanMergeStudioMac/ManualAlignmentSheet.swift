import SwiftUI
import simd

struct ManualAlignmentSheet: View {
    let scope: ManualMergeScope
    let onSubmit: (ManualMergeStart) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var reference: ManualCapturePreview?
    @State private var moving: ManualCapturePreview?
    @State private var referenceIndices: [Int] = []
    @State private var movingIndices: [Int] = []
    @State private var feedback: String?
    @State private var loadError: String?
    @State private var loadID = UUID()
    private let maxPairs = 12

    private var referenceNext: Bool { referenceIndices.count == movingIndices.count }
    private var ready: Bool { reference != nil && moving != nil }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Manual start for geometry merge").font(.title2)
            Text("Option-click a visible sample on the same physical feature in each preview. Use 4 or more pairs if possible (3 minimum), at least 15 cm apart, forming a wide triangle or spread across the shared geometry. Avoid repeated or movable features.")
            Text("Drag to orbit · Scroll to zoom · These points only initialize ICP. Surface checks can still reject the merge.")
                .font(.caption).foregroundStyle(.secondary)
            if let reference, let moving {
                HStack(spacing: 10) {
                    pane(reference, isReference: true)
                    pane(moving, isReference: false)
                }
            } else if let loadError {
                ContentUnavailableView {
                    Label("Could Not Load Manual Previews", systemImage: "exclamationmark.triangle")
                } description: {
                    Text(loadError)
                } actions: {
                    Button("Retry Previews") { self.loadError = nil; loadID = UUID() }
                }
            } else {
                ProgressView("Loading two bounded LiDAR previews…").frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            if ready {
                Text(movingIndices.count == maxPairs ? "12 of 12 pairs selected."
                     : "\(movingIndices.count) complete pairs · Pair \(movingIndices.count + 1): select \(referenceNext ? "REFERENCE" : "MOVING")")
                    .font(.headline)
            }
            if let feedback { Text(feedback).foregroundStyle(.orange).font(.caption) }
            HStack {
                Button("Undo Last Point", action: undo).disabled(referenceIndices.isEmpty)
                Button("Reset Points") {
                    referenceIndices = []
                    movingIndices = []
                    feedback = nil
                }.disabled(referenceIndices.isEmpty)
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Try Merge from These Pairs", action: submit)
                    .buttonStyle(.borderedProminent).disabled(!ready || !referenceNext || movingIndices.count < 3)
            }
        }
        .padding(16)
        .frame(minWidth: 780, idealWidth: 980, minHeight: 450, idealHeight: 610)
        .task(id: loadID) { await load() }
    }

    private func pane(_ preview: ManualCapturePreview, isReference: Bool) -> some View {
        let active = movingIndices.count < maxPairs && referenceNext == isReference
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(isReference ? "REFERENCE (fixed)" : "MOVING").font(.headline)
                Spacer()
                if active { Text("Pick #\(movingIndices.count + 1)").foregroundStyle(Color.accentColor).font(.caption.bold()) }
            }
            Text(isReference ? scope.reference : scope.moving).font(.caption).lineLimit(1).truncationMode(.middle)
            AlignmentViewport(preview: preview, indices: isReference ? referenceIndices : movingIndices) { index in
                pick(index, in: preview, isReference: isReference)
            }
            .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(active ? Color.accentColor : .clear, lineWidth: 2)
                .allowsHitTesting(false))
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @MainActor private func load() async {
        do {
            async let ref = RawCapturePreviewClient.manualPreview(for: scope.reference)
            async let mov = RawCapturePreviewClient.manualPreview(for: scope.moving)
            let (r, m) = try await (ref, mov)
            try Task.checkCancellation()
            reference = r
            moving = m
        } catch {
            guard !Task.isCancelled else { return }
            loadError = error.localizedDescription
        }
    }

    private func pick(_ index: Int?, in preview: ManualCapturePreview, isReference: Bool) {
        guard movingIndices.count < maxPairs else { feedback = "Undo or reset to change your picks."; return }
        guard referenceNext == isReference else { feedback = "Pick in the highlighted preview first."; return }
        guard let index else { feedback = "No visible sample there. Zoom in and Option-click a point."; return }
        let positions = preview.cloud.positions
        let prior = isReference ? referenceIndices : movingIndices
        guard prior.allSatisfy({ simd_distance(positions[index], positions[$0]) >= 0.15 }) else {
            feedback = "Choose a point at least 15 cm from the other picks in this preview."
            return
        }
        if isReference { referenceIndices.append(index) } else { movingIndices.append(index) }
        feedback = nil
    }

    private func undo() {
        if !referenceNext { referenceIndices.removeLast() }
        else if !movingIndices.isEmpty { movingIndices.removeLast() }
        feedback = nil
    }

    private func submit() {
        guard let reference, let moving, referenceNext, movingIndices.count >= 3 else { return }
        onSubmit(ManualMergeStart(moving: .init(capture: scope.moving, preview_token: moving.token,
                                               indices: movingIndices),
                                  reference: .init(capture: scope.reference, preview_token: reference.token,
                                                  indices: referenceIndices)))
        dismiss()
    }
}

private struct AlignmentViewport: View {
    let preview: ManualCapturePreview
    let indices: [Int]
    let onPick: (Int?) -> Void
    @State private var fitID = UUID()

    var body: some View {
        VStack(alignment: .trailing, spacing: 4) {
            CaptureCloudSceneView(cloud: preview.cloud, pickedIndices: indices, onPick: onPick)
                .id(fitID).frame(maxWidth: .infinity, maxHeight: .infinity)
                .clipShape(RoundedRectangle(cornerRadius: 8))
            Button("Fit View") { fitID = UUID() }
        }
    }
}
