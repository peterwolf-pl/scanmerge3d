import AppKit
import SwiftUI

@MainActor
final class FloorPlanViewModel: ObservableObject {
    enum SourceKind: String, CaseIterable {
        case capture = "LiDAR Capture"
        case roomplan = "RoomPlan JSON"
        var apiValue: String { self == .capture ? "capture" : "roomplan" }
    }

    enum DisplayMode: String, CaseIterable {
        case plan2D = "2D Blueprint"
        case walls3D = "3D Walls"
    }

    @Published var sourceKind: SourceKind = .capture
    @Published var displayMode: DisplayMode = .plan2D
    @Published var captures: [StudioCapture] = []
    @Published var roomplans: [String] = []
    @Published var generated: [FloorPlanCatalogItem] = []
    @Published var selectedSource: String = ""
    @Published var selectedStem: String = ""
    @Published var referenceSession: String = ""
    @Published var stitchTarget: String = ""
    @Published var stitchMoving: String = ""
    @Published var outputName: String = ""
    @Published var straighten: Bool = true
    @Published var straightenObjects: Bool = true
    @Published var objectSnapDeg: Double = 15.0
    @Published var objectWallSnapM: Double = 0.10
    @Published var saveScene: Bool = true
    @Published var orthoSnapDeg: Double = 8.0
    @Published var busy: Bool = false
    @Published var status: String = "Select a LiDAR capture or RoomPlan scan to extract & straighten 2D/3D walls."
    @Published var plan: FloorPlanDocument?
    @Published var wallOBJURL: URL?
    @Published var sceneName: String?

    func refresh() async {
        do {
            async let capsTask = FloorPlanClient.captures()
            async let catTask = FloorPlanClient.catalog()
            let (caps, cat) = try await (capsTask, catTask)
            captures = caps
            roomplans = cat.roomplans
            generated = cat.generated
            syncDefaultSelections()
            if selectedStem.isEmpty, let first = generated.first?.stem {
                selectedStem = first
                await loadSelectedGenerated()
            }
        } catch {
            status = error.localizedDescription
        }
    }

    func syncDefaultSelections() {
        let available = sourceKind == .capture ? captures.map(\.name) : roomplans
        if !available.contains(selectedSource) {
            selectedSource = available.first ?? ""
        }
        let stitchOptions = roomplans + generated.map { "\($0.stem).plan.json" }
        if !stitchOptions.contains(stitchTarget) { stitchTarget = stitchOptions.first ?? "" }
        if !stitchOptions.contains(stitchMoving) { stitchMoving = stitchOptions.dropFirst().first ?? "" }
    }

    func generate() async {
        guard !selectedSource.isEmpty else {
            status = "Choose a capture or RoomPlan file first."
            return
        }
        busy = true
        status = "Extracting and straightening 2D/3D walls..."
        defer { busy = false }
        do {
            let res = try await FloorPlanClient.generate(
                sourceKind: sourceKind.apiValue,
                sourceName: selectedSource,
                outputName: outputName.trimmingCharacters(in: .whitespacesAndNewlines),
                straighten: straighten,
                orthoSnapDeg: orthoSnapDeg,
                straightenObjects: straightenObjects,
                objectSnapDeg: objectSnapDeg,
                objectWallSnapM: objectWallSnapM,
                saveScene: saveScene,
                referenceSession: referenceSession
            )
            plan = res.plan
            selectedStem = res.stem
            sceneName = res.scene_name
            wallOBJURL = try? await FloorPlanClient.downloadOBJ(stem: res.stem)
            let sceneMsg = res.scene_name.map { " • 3D Scene: \($0)" } ?? ""
            status = "Generated \(res.stem): \(res.plan.metrics.wall_count) walls, \(res.plan.metrics.object_count ?? 0) objects, \(String(format: "%.2f", res.plan.metrics.floor_area_m2)) m²\(sceneMsg)"
            await refresh()
        } catch {
            status = error.localizedDescription
        }
    }

    func applyObjectStraighten() async {
        guard !selectedStem.isEmpty else { return }
        busy = true
        status = "Straightening detected furniture..."
        defer { busy = false }
        do {
            let res = try await FloorPlanClient.straightenObjects(
                stem: selectedStem,
                objectSnapDeg: objectSnapDeg,
                objectWallSnapM: objectWallSnapM,
                saveScene: saveScene,
                referenceSession: referenceSession
            )
            plan = res.plan
            sceneName = res.scene_name
            wallOBJURL = try? await FloorPlanClient.downloadOBJ(stem: res.stem)
            status = "Straightened \(res.plan.metrics.object_count ?? 0) furniture item(s) on \(res.stem)"
            await refresh()
        } catch {
            status = error.localizedDescription
        }
    }

    func stitch() async {
        guard !stitchTarget.isEmpty, !stitchMoving.isEmpty, stitchTarget != stitchMoving else {
            status = "Choose two different plans to stitch by shared door."
            return
        }
        busy = true
        status = "Stitching rooms by matching door..."
        defer { busy = false }
        do {
            let res = try await FloorPlanClient.stitch(
                targetPlan: stitchTarget,
                movingPlan: stitchMoving,
                outputName: outputName.trimmingCharacters(in: .whitespacesAndNewlines),
                straighten: straighten,
                orthoSnapDeg: orthoSnapDeg,
                saveScene: saveScene,
                referenceSession: referenceSession
            )
            plan = res.plan
            selectedStem = res.stem
            sceneName = res.scene_name
            wallOBJURL = try? await FloorPlanClient.downloadOBJ(stem: res.stem)
            let sceneMsg = res.scene_name.map { " • 3D Scene: \($0)" } ?? ""
            status = "Stitched \(res.stem): \(res.plan.metrics.wall_count) walls, \(String(format: "%.2f", res.plan.metrics.floor_area_m2)) m²\(sceneMsg)"
            await refresh()
        } catch {
            status = error.localizedDescription
        }
    }

    func loadSelectedGenerated() async {
        guard !selectedStem.isEmpty else { return }
        do {
            plan = try await FloorPlanClient.loadPlan(stem: selectedStem)
            sceneName = generated.first(where: { $0.stem == selectedStem })?.scene_name
            wallOBJURL = try? await FloorPlanClient.downloadOBJ(stem: selectedStem)
            if let p = plan {
                let sceneMsg = sceneName.map { " • 3D Scene: \($0)" } ?? ""
                status = "\(selectedStem): \(p.metrics.wall_count) walls, \(String(format: "%.2f", p.metrics.floor_area_m2)) m²\(sceneMsg)"
            }
        } catch {
            status = error.localizedDescription
        }
    }

    func openExport(kind: String) {
        guard !selectedStem.isEmpty else { return }
        NSWorkspace.shared.open(FloorPlanClient.exportURL(stem: selectedStem, kind: kind))
    }
}

struct FloorPlanView: View {
    @ObservedObject var model: FloorPlanViewModel

    var body: some View {
        VStack(spacing: 10) {
            controlsBar
            stitchBar
            statusBar
            if model.displayMode == .walls3D {
                SceneKitPreview(url: model.wallOBJURL)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(Color(red: 0.055, green: 0.07, blue: 0.086))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
            } else {
                FloorPlanBlueprintCanvas(plan: model.plan)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(Color(red: 0.055, green: 0.07, blue: 0.086))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
            }
        }
        .task { await model.refresh() }
    }

    private var controlsBar: some View {
        HStack(spacing: 8) {
            Picker("Source", selection: $model.sourceKind) {
                ForEach(FloorPlanViewModel.SourceKind.allCases, id: \.self) { kind in
                    Text(kind.rawValue).tag(kind)
                }
            }
            .frame(width: 140)
            .onChange(of: model.sourceKind) { _, _ in model.syncDefaultSelections() }

            Picker("Input", selection: $model.selectedSource) {
                if model.sourceKind == .capture {
                    ForEach(model.captures) { cap in
                        Text(cap.label ?? cap.name).tag(cap.name)
                    }
                } else {
                    ForEach(model.roomplans, id: \.self) { name in
                        Text(name).tag(name)
                    }
                }
            }

            Toggle("Straighten", isOn: $model.straighten)
            Toggle("Furn. Snap", isOn: $model.straightenObjects)
            Toggle("Save 3D Scene", isOn: $model.saveScene)
            HStack(spacing: 4) {
                Text("Ortho°")
                TextField("8", value: $model.orthoSnapDeg, format: .number)
                    .frame(width: 40)
                    .textFieldStyle(.roundedBorder)
            }
            Button("Generate 2D + 3D") { Task { await model.generate() } }
                .buttonStyle(.borderedProminent)
                .disabled(model.busy || model.selectedSource.isEmpty)
            Button("Straighten Furn.") { Task { await model.applyObjectStraighten() } }
                .disabled(model.busy || model.selectedStem.isEmpty)
            Button("Refresh") { Task { await model.refresh() } }
        }
    }

    private var stitchBar: some View {
        HStack(spacing: 8) {
            let stitchChoices = model.roomplans + model.generated.map { "\($0.stem).plan.json" }
            Picker("Base room", selection: $model.stitchTarget) {
                ForEach(stitchChoices, id: \.self) { Text($0).tag($0) }
            }
            Picker("Join room", selection: $model.stitchMoving) {
                ForEach(stitchChoices, id: \.self) { Text($0).tag($0) }
            }
            Button("Stitch by Door") { Task { await model.stitch() } }
                .disabled(model.busy || stitchChoices.count < 2)

            Divider().frame(height: 18)

            Picker("Saved", selection: $model.selectedStem) {
                ForEach(model.generated) { item in
                    Text(item.stem).tag(item.stem)
                }
            }
            .onChange(of: model.selectedStem) { _, _ in Task { await model.loadSelectedGenerated() } }

            Picker("View", selection: $model.displayMode) {
                ForEach(FloorPlanViewModel.DisplayMode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            .frame(width: 170)

            Button("DXF") { model.openExport(kind: "dxf") }.disabled(model.selectedStem.isEmpty)
            Button("SVG") { model.openExport(kind: "svg") }.disabled(model.selectedStem.isEmpty)
            Button("PDF") { model.openExport(kind: "pdf") }.disabled(model.selectedStem.isEmpty)
            Button("GLB") { model.openExport(kind: "glb") }.disabled(model.selectedStem.isEmpty)
            Button("PLY") { model.openExport(kind: "ply") }.disabled(model.selectedStem.isEmpty)
            Button("OBJ") { model.openExport(kind: "obj") }.disabled(model.selectedStem.isEmpty)
        }
        .font(.caption)
    }

    private var statusBar: some View {
        HStack {
            Text(model.status).font(.caption).foregroundStyle(.secondary)
            Spacer()
            if let m = model.plan?.metrics {
                Text("Walls: \(m.wall_count) • Objects: \(m.object_count ?? 0) • Length: \(String(format: "%.2f", m.total_wall_length_m)) m • Area: \(String(format: "%.2f", m.floor_area_m2)) m² • Angle: \(String(format: "%.1f", m.dominant_angle_deg))°")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.teal)
            }
        }
    }
}

struct FloorPlanBlueprintCanvas: View {
    let plan: FloorPlanDocument?

    var body: some View {
        Canvas { context, size in
            guard let plan, !plan.walls.isEmpty else {
                let text = Text("No floor plan generated yet. Pick a LiDAR capture or RoomPlan JSON and click Extract & Straighten.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                context.draw(text, at: CGPoint(x: size.width / 2, y: size.height / 2))
                return
            }

            let minX = plan.bounds.count >= 4 ? plan.bounds[0] : -1
            let minY = plan.bounds.count >= 4 ? plan.bounds[1] : -1
            let maxX = plan.bounds.count >= 4 ? plan.bounds[2] : 1
            let maxY = plan.bounds.count >= 4 ? plan.bounds[3] : 1
            let spanX = max(0.5, maxX - minX)
            let spanY = max(0.5, maxY - minY)
            let pad: CGFloat = 36
            let scale = min((size.width - 2 * pad) / spanX, (size.height - 2 * pad) / spanY)
            let ox = (size.width - spanX * scale) * 0.5
            let oy = (size.height - spanY * scale) * 0.5

            func pt(_ x: Double, _ y: Double) -> CGPoint {
                CGPoint(x: ox + (x - minX) * scale, y: oy + (y - minY) * scale)
            }

            // Floor polygons
            for fl in plan.floors where fl.polygon.count >= 3 {
                var path = Path()
                path.move(to: pt(fl.polygon[0][0], fl.polygon[0][1]))
                for c in fl.polygon.dropFirst() { path.addLine(to: pt(c[0], c[1])) }
                path.closeSubpath()
                context.fill(path, with: .color(Color(red: 0.09, green: 0.13, blue: 0.17)))
            }

            // Detected / straightened furniture footprints
            for obj in plan.objects ?? [] where obj.corners.count >= 3 {
                var path = Path()
                path.move(to: pt(obj.corners[0][0], obj.corners[0][1]))
                for c in obj.corners.dropFirst() { path.addLine(to: pt(c[0], c[1])) }
                path.closeSubpath()
                context.fill(path, with: .color(Color(red: 0.28, green: 0.22, blue: 0.12, opacity: 0.65)))
                context.stroke(path, with: .color(Color(red: 0.89, green: 0.66, blue: 0.29)), lineWidth: 1.5)
                if obj.center.count >= 2 {
                    context.draw(
                        Text(obj.category).font(.caption2).foregroundStyle(Color(red: 0.94, green: 0.78, blue: 0.47)),
                        at: pt(obj.center[0], obj.center[1])
                    )
                }
            }

            // Wall pieces with opening cut-outs
            let pieces = plan.wall_pieces
            for piece in pieces where piece.start.count >= 2 && piece.end.count >= 2 {
                let sx = piece.start[0], sy = piece.start[1]
                let ex = piece.end[0], ey = piece.end[1]
                let len = hypot(ex - sx, ey - sy)
                guard len > 1e-6 else { continue }
                let nx = -(ey - sy) / len * (0.5 * piece.thickness)
                let ny = (ex - sx) / len * (0.5 * piece.thickness)
                var poly = Path()
                poly.move(to: pt(sx + nx, sy + ny))
                poly.addLine(to: pt(ex + nx, ey + ny))
                poly.addLine(to: pt(ex - nx, ey - ny))
                poly.addLine(to: pt(sx - nx, sy - ny))
                poly.closeSubpath()
                context.fill(poly, with: .color(Color(red: 0.86, green: 0.90, blue: 0.95)))
                context.stroke(poly, with: .color(Color(red: 0.54, green: 0.74, blue: 0.91)), lineWidth: 1)
            }

            let wallMap = Dictionary(uniqueKeysWithValues: plan.walls.map { ($0.id, $0) })

            // Doors
            for door in plan.doors {
                guard let w = wallMap[door.wall_id], w.start.count >= 2, w.end.count >= 2 else { continue }
                let sx = w.start[0], sy = w.start[1], ex = w.end[0], ey = w.end[1]
                let len = hypot(ex - sx, ey - sy)
                guard len > 1e-6 else { continue }
                let ux = (ex - sx) / len, uy = (ey - sy) / len
                let cx = sx + (ex - sx) * door.position, cy = sy + (ey - sy) * door.position
                let half = 0.5 * door.width
                var line = Path()
                line.move(to: pt(cx - half * ux, cy - half * uy))
                line.addLine(to: pt(cx + half * ux, cy + half * uy))
                context.stroke(line, with: .color(Color(red: 0.27, green: 0.85, blue: 0.68)), lineWidth: 3)
            }

            // Windows
            for win in plan.windows {
                guard let w = wallMap[win.wall_id], w.start.count >= 2, w.end.count >= 2 else { continue }
                let sx = w.start[0], sy = w.start[1], ex = w.end[0], ey = w.end[1]
                let len = hypot(ex - sx, ey - sy)
                guard len > 1e-6 else { continue }
                let ux = (ex - sx) / len, uy = (ey - sy) / len
                let cx = sx + (ex - sx) * win.position, cy = sy + (ey - sy) * win.position
                let half = 0.5 * win.width
                var line = Path()
                line.move(to: pt(cx - half * ux, cy - half * uy))
                line.addLine(to: pt(cx + half * ux, cy + half * uy))
                context.stroke(line, with: .color(Color(red: 0.35, green: 0.75, blue: 1.0)), lineWidth: 3)
            }

            // Dimension labels
            for w in plan.walls where w.start.count >= 2 && w.end.count >= 2 {
                let len = hypot(w.end[0] - w.start[0], w.end[1] - w.start[1])
                guard len >= 0.30 else { continue }
                let mid = pt(0.5 * (w.start[0] + w.end[0]), 0.5 * (w.start[1] + w.end[1]))
                context.draw(
                    Text(String(format: "%.2fm", len)).font(.caption2).foregroundStyle(.secondary),
                    at: CGPoint(x: mid.x, y: mid.y - 8)
                )
            }

            // Room labels
            for sec in plan.sections where sec.center.count >= 2 {
                context.draw(
                    Text(sec.label).font(.caption.weight(.semibold)).foregroundStyle(.white),
                    at: pt(sec.center[0], sec.center[1])
                )
            }

            let priorNote = Text(plan.metadata.coordinate_status ?? "Derived floor plan prior; not surveyed")
                .font(.caption2)
                .foregroundStyle(.secondary)
            context.draw(priorNote, at: CGPoint(x: 160, y: size.height - 12))
        }
    }
}
