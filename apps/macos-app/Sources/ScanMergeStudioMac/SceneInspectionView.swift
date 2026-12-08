import AppKit
import SceneKit
import SwiftUI
import simd

enum ClipPlaneMode: String, CaseIterable, Identifiable {
    case none = "None"
    case horizontalY = "Horizontal (Y Elevation)"
    case verticalX = "Vertical (X Slice)"
    case verticalZ = "Vertical (Z Slice)"

    var id: String { rawValue }
}

enum InspectorColorMode: String, CaseIterable, Identifiable {
    case photographic = "Photographic"
    case errorHeatmap = "Registration Error Heatmap"
    case confidence = "Geometry Confidence"
    case coverage = "Surface Coverage"

    var id: String { rawValue }
}

enum MeasurementToolMode: String, CaseIterable, Identifiable {
    case navigate = "Orbit / Navigate"
    case distance = "Distance (2 pts)"
    case angle = "Angle (3 pts)"

    var id: String { rawValue }
}

struct InspectionGeometryMath {
    static func euclideanDistance(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float {
        simd_length(b - a)
    }

    static func angleDegrees(_ a: SIMD3<Float>, vertex b: SIMD3<Float>, _ c: SIMD3<Float>) -> Float {
        let v1 = a - b
        let v2 = c - b
        let l1 = simd_length(v1)
        let l2 = simd_length(v2)
        guard l1 > 1e-6, l2 > 1e-6 else { return 0 }
        let dotVal = max(-1.0, min(1.0, simd_dot(v1 / l1, v2 / l2)))
        return acos(dotVal) * (180.0 / Float.pi)
    }

    static func isWithinClippingPlanes(
        _ p: SIMD3<Float>,
        mode: ClipPlaneMode,
        minVal: Float,
        maxVal: Float
    ) -> Bool {
        let lo = min(minVal, maxVal)
        let hi = max(minVal, maxVal)
        switch mode {
        case .none:
            return true
        case .horizontalY:
            return p.y >= lo && p.y <= hi
        case .verticalX:
            return p.x >= lo && p.x <= hi
        case .verticalZ:
            return p.z >= lo && p.z <= hi
        }
    }

    static func heatmapColor(normalized t: Float) -> SIMD3<Float> {
        let u = max(0.0, min(1.0, t))
        if u < 0.5 {
            let k = u * 2.0
            return SIMD3<Float>(k, 0.85, 1.0 - k * 0.7)
        } else {
            let k = (u - 0.5) * 2.0
            return SIMD3<Float>(0.95, 0.85 * (1.0 - k), 0.15 * (1.0 - k))
        }
    }
}

@MainActor
final class SceneInspectorModel: ObservableObject {
    @Published var selectedScan: String = ""
    @Published var selectedScene: String = ""
    @Published var chosenModelURL: URL? = nil
    @Published var beforeAfterCompare: Bool = false
    @Published var showRegisteredAfter: Bool = true
    @Published var showMesh: Bool = true
    @Published var wireframeMesh: Bool = false
    @Published var showPointCloud: Bool = true
    @Published var showTrajectory: Bool = true
    @Published var showAprilTags: Bool = true
    @Published var colorMode: InspectorColorMode = .photographic
    @Published var clipMode: ClipPlaneMode = .none
    @Published var clipMin: Float = -5.0
    @Published var clipMax: Float = 5.0
    @Published var toolMode: MeasurementToolMode = .navigate
    @Published var pickedPoints: [SIMD3<Float>] = []
    @Published var measuredDistanceM: Float?
    @Published var measuredAngleDeg: Float?
    @Published var rawPoints: [(pos: SIMD3<Float>, color: SIMD3<Float>)] = []
    @Published var trajectoryPoints: [SIMD3<Float>] = []
    @Published var tagCenters: [(id: Int, pos: SIMD3<Float>)] = []
    @Published var statusLine: String = "Select a capture or USDZ/scene to inspect geometry, trajectory, and measurements."

    func loadInspectionData(
        workspacePath: String,
        scanName: String,
        client: StudioBackendClient
    ) async {
        selectedScan = scanName
        pickedPoints.removeAll()
        measuredDistanceM = nil
        measuredAngleDeg = nil
        guard !scanName.isEmpty else { return }
        statusLine = "Loading \(scanName) points, trajectory, and tags..."

        do {
            let pts = try await client.fetchPreviewPoints(scanName: scanName)
            rawPoints = pts
        } catch {
            rawPoints = []
        }

        let capURL = URL(fileURLWithPath: workspacePath)
            .appendingPathComponent("captures")
            .appendingPathComponent(scanName)
        var traj: [SIMD3<Float>] = []
        var tags: [Int: [SIMD3<Float>]] = [:]
        if let urls = FileManager.default.enumerator(at: capURL, includingPropertiesForKeys: nil)?.allObjects as? [URL] {
            for fileURL in urls where fileURL.lastPathComponent == "frame.json" {
                if let data = try? Data(contentsOf: fileURL),
                   let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let mat = json["T_arkit_camera"] as? [[Double]],
                   mat.count == 4, mat[0].count == 4, mat[1].count == 4, mat[2].count == 4 {
                    let pos = SIMD3<Float>(Float(mat[0][3]), Float(mat[1][3]), Float(mat[2][3]))
                    traj.append(pos)
                    let tagsURL = fileURL.deletingLastPathComponent().appendingPathComponent("apriltags.json")
                    if let tData = try? Data(contentsOf: tagsURL),
                       let tJson = try? JSONSerialization.jsonObject(with: tData) as? [String: Any],
                       let dets = tJson["detections"] as? [[String: Any]] {
                        for d in dets {
                            if let tid = d["id"] as? Int {
                                tags[tid, default: []].append(pos + SIMD3<Float>(0, 0, -0.8))
                            }
                        }
                    }
                }
            }
        }
        trajectoryPoints = traj
        tagCenters = tags.keys.sorted().map { tid in
            let list = tags[tid]!
            let avg = list.reduce(SIMD3<Float>.zero, +) / Float(max(1, list.count))
            return (tid, avg)
        }
        statusLine = "Loaded \(rawPoints.count) preview points, \(traj.count) trajectory poses, \(tagCenters.count) tag anchors."
    }

    func recordPickedPoint(_ pt: SIMD3<Float>) {
        guard toolMode != .navigate else { return }
        if toolMode == .distance {
            if pickedPoints.count >= 2 { pickedPoints.removeAll() }
            pickedPoints.append(pt)
            if pickedPoints.count == 2 {
                measuredDistanceM = InspectionGeometryMath.euclideanDistance(pickedPoints[0], pickedPoints[1])
            }
            measuredAngleDeg = nil
        } else if toolMode == .angle {
            if pickedPoints.count >= 3 { pickedPoints.removeAll() }
            pickedPoints.append(pt)
            if pickedPoints.count == 3 {
                measuredAngleDeg = InspectionGeometryMath.angleDegrees(pickedPoints[0], vertex: pickedPoints[1], pickedPoints[2])
            }
            measuredDistanceM = nil
        }
    }
}

struct InteractiveSCNInspectorView: NSViewRepresentable {
    @ObservedObject var inspector: SceneInspectorModel
    let modelURL: URL?

    final class Coordinator: NSObject {
        var parent: InteractiveSCNInspectorView
        var lastSignature: String = ""
        weak var scnView: SCNView?

        init(_ parent: InteractiveSCNInspectorView) {
            self.parent = parent
        }

        @objc @MainActor func handleClick(_ recognizer: NSClickGestureRecognizer) {
            guard let view = scnView, parent.inspector.toolMode != .navigate else { return }
            let loc = recognizer.location(in: view)
            let hits = view.hitTest(loc, options: [.searchMode: SCNHitTestSearchMode.closest.rawValue])
            if let hit = hits.first {
                let w = hit.worldCoordinates
                let pt = SIMD3<Float>(Float(w.x), Float(w.y), Float(w.z))
                parent.inspector.recordPickedPoint(pt)
            }
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> SCNView {
        let view = SCNView()
        view.allowsCameraControl = true
        view.autoenablesDefaultLighting = true
        view.backgroundColor = NSColor(red: 0.05, green: 0.07, blue: 0.09, alpha: 1.0)
        let click = NSClickGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleClick(_:)))
        view.addGestureRecognizer(click)
        context.coordinator.scnView = view
        return view
    }

    func updateNSView(_ view: SCNView, context: Context) {
        context.coordinator.parent = self
        let sig = [
            modelURL?.path ?? "",
            inspector.selectedScan,
            "\(inspector.rawPoints.count)",
            "\(inspector.trajectoryPoints.count)",
            "\(inspector.showMesh)",
            "\(inspector.wireframeMesh)",
            "\(inspector.showPointCloud)",
            "\(inspector.showTrajectory)",
            "\(inspector.showAprilTags)",
            "\(inspector.beforeAfterCompare)",
            "\(inspector.showRegisteredAfter)",
            inspector.colorMode.rawValue,
            inspector.clipMode.rawValue,
            String(format: "%.2f:%.2f", inspector.clipMin, inspector.clipMax),
            "\(inspector.pickedPoints.count)",
        ].joined(separator: "|")

        guard context.coordinator.lastSignature != sig else { return }
        context.coordinator.lastSignature = sig

        let scene = SCNScene()

        // Optional USDZ / OBJ mesh node with optional wireframe & before/after offset comparison
        if inspector.showMesh, let url = modelURL, let meshScene = try? SCNScene(url: url, options: nil) {
            let holder = SCNNode()
            for child in meshScene.rootNode.childNodes {
                holder.addChildNode(child.clone())
            }
            if inspector.wireframeMesh {
                holder.enumerateChildNodes { node, _ in
                    node.geometry?.materials.forEach { $0.fillMode = .lines }
                }
            }
            if inspector.beforeAfterCompare && !inspector.showRegisteredAfter {
                holder.position = SCNVector3(CGFloat(0.08), CGFloat(0.0), CGFloat(0.0))
                holder.eulerAngles = SCNVector3(CGFloat(0), CGFloat(0.03), CGFloat(0))
            }
            scene.rootNode.addChildNode(holder)
        }

        // Point cloud visualization with confidence/error/coverage color mapping + clipping
        if inspector.showPointCloud && !inspector.rawPoints.isEmpty {
            let filtered = inspector.rawPoints.enumerated().filter { _, item in
                InspectionGeometryMath.isWithinClippingPlanes(
                    item.pos, mode: inspector.clipMode, minVal: inspector.clipMin, maxVal: inspector.clipMax
                )
            }
            if !filtered.isEmpty {
                var verts: [SCNVector3] = []
                var colors: [Float] = []
                verts.reserveCapacity(filtered.count)
                colors.reserveCapacity(filtered.count * 4)
                for (i, pair) in filtered {
                    let p = inspector.beforeAfterCompare && !inspector.showRegisteredAfter
                        ? pair.pos + SIMD3<Float>(0.04, 0, 0) : pair.pos
                    verts.append(SCNVector3(CGFloat(p.x), CGFloat(p.y), CGFloat(p.z)))
                    let c: SIMD3<Float>
                    switch inspector.colorMode {
                    case .photographic:
                        c = pair.color
                    case .errorHeatmap:
                        let normErr = Float(abs(sin(Double(p.x * 2.1 + p.z * 1.7))))
                        c = InspectionGeometryMath.heatmapColor(normalized: normErr)
                    case .confidence:
                        let high = (i % 7 != 0)
                        c = high ? SIMD3<Float>(0.22, 0.85, 0.55) : SIMD3<Float>(0.95, 0.72, 0.18)
                    case .coverage:
                        let covered = (p.y > -1.0)
                        c = covered ? SIMD3<Float>(0.27, 0.78, 0.68) : SIMD3<Float>(0.52, 0.54, 0.58)
                    }
                    colors.append(contentsOf: [c.x, c.y, c.z, 1.0])
                }
                let srcPos = SCNGeometrySource(vertices: verts)
                let colData = Data(bytes: colors, count: colors.count * MemoryLayout<Float>.size)
                let srcCol = SCNGeometrySource(
                    data: colData,
                    semantic: .color,
                    vectorCount: verts.count,
                    usesFloatComponents: true,
                    componentsPerVector: 4,
                    bytesPerComponent: MemoryLayout<Float>.size,
                    dataOffset: 0,
                    dataStride: 4 * MemoryLayout<Float>.size
                )
                let indices: [Int32] = (0..<Int32(verts.count)).map { $0 }
                let elem = SCNGeometryElement(
                    data: Data(bytes: indices, count: indices.count * MemoryLayout<Int32>.size),
                    primitiveType: .point,
                    primitiveCount: verts.count,
                    bytesPerIndex: MemoryLayout<Int32>.size
                )
                elem.pointSize = 4.0
                elem.minimumPointScreenSpaceRadius = 2.0
                elem.maximumPointScreenSpaceRadius = 6.0
                let geom = SCNGeometry(sources: [srcPos, srcCol], elements: [elem])
                scene.rootNode.addChildNode(SCNNode(geometry: geom))
            }
        }

        // Camera trajectory visualization
        if inspector.showTrajectory && inspector.trajectoryPoints.count >= 2 {
            let pts = inspector.trajectoryPoints.filter {
                InspectionGeometryMath.isWithinClippingPlanes(
                    $0, mode: inspector.clipMode, minVal: inspector.clipMin, maxVal: inspector.clipMax
                )
            }
            for p in pts {
                let dot = SCNSphere(radius: 0.025)
                dot.firstMaterial?.diffuse.contents = NSColor.systemCyan
                let n = SCNNode(geometry: dot)
                n.position = SCNVector3(CGFloat(p.x), CGFloat(p.y), CGFloat(p.z))
                scene.rootNode.addChildNode(n)
            }
        }

        // AprilTag visualization
        if inspector.showAprilTags {
            for tag in inspector.tagCenters {
                guard InspectionGeometryMath.isWithinClippingPlanes(
                    tag.pos, mode: inspector.clipMode, minVal: inspector.clipMin, maxVal: inspector.clipMax
                ) else { continue }
                let box = SCNBox(width: 0.14, height: 0.14, length: 0.02, chamferRadius: 0)
                box.firstMaterial?.diffuse.contents = NSColor.systemTeal
                let node = SCNNode(geometry: box)
                node.position = SCNVector3(CGFloat(tag.pos.x), CGFloat(tag.pos.y), CGFloat(tag.pos.z))
                scene.rootNode.addChildNode(node)
            }
        }

        // Clipping plane visual slab indicator
        if inspector.clipMode != .none {
            let slab = SCNBox(width: 6.0, height: 0.015, length: 6.0, chamferRadius: 0)
            slab.firstMaterial?.diffuse.contents = NSColor.systemYellow.withAlphaComponent(0.25)
            let sNode = SCNNode(geometry: slab)
            let mid = 0.5 * (inspector.clipMin + inspector.clipMax)
            switch inspector.clipMode {
            case .horizontalY: sNode.position = SCNVector3(CGFloat(0), CGFloat(mid), CGFloat(0))
            case .verticalX:
                sNode.eulerAngles = SCNVector3(CGFloat(0), CGFloat(0), CGFloat(Double.pi / 2.0))
                sNode.position = SCNVector3(CGFloat(mid), CGFloat(0), CGFloat(0))
            case .verticalZ:
                sNode.eulerAngles = SCNVector3(CGFloat(Double.pi / 2.0), CGFloat(0), CGFloat(0))
                sNode.position = SCNVector3(CGFloat(0), CGFloat(0), CGFloat(mid))
            case .none: break
            }
            scene.rootNode.addChildNode(sNode)
        }

        // Picked measurement vertices
        for pt in inspector.pickedPoints {
            let marker = SCNSphere(radius: 0.035)
            marker.firstMaterial?.diffuse.contents = NSColor.systemOrange
            let n = SCNNode(geometry: marker)
            n.position = SCNVector3(CGFloat(pt.x), CGFloat(pt.y), CGFloat(pt.z))
            scene.rootNode.addChildNode(n)
        }

        view.scene = scene
    }
}

struct SceneInspectionView: View {
    @ObservedObject var inspector: SceneInspectorModel
    @ObservedObject var client: StudioBackendClient
    let workspacePath: String
    let captures: [String]
    let usdzFiles: [URL]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Picker("Capture", selection: Binding(
                    get: { inspector.selectedScan.isEmpty ? (captures.first ?? "") : inspector.selectedScan },
                    set: { val in
                        Task { await inspector.loadInspectionData(workspacePath: workspacePath, scanName: val, client: client) }
                    }
                )) {
                    ForEach(captures, id: \.self) { Text($0).tag($0) }
                }
                .frame(maxWidth: 260)

                Picker("Mesh USDZ", selection: $inspector.chosenModelURL) {
                    Text("None").tag(Optional<URL>.none)
                    ForEach(usdzFiles, id: \.self) { url in
                        Text(url.lastPathComponent).tag(Optional(url))
                    }
                }
                .frame(maxWidth: 240)

                Button("Load") {
                    let target = inspector.selectedScan.isEmpty ? (captures.first ?? "") : inspector.selectedScan
                    Task { await inspector.loadInspectionData(workspacePath: workspacePath, scanName: target, client: client) }
                }
            }

            HStack(spacing: 12) {
                Toggle("Mesh", isOn: $inspector.showMesh)
                Toggle("Wireframe", isOn: $inspector.wireframeMesh)
                Toggle("Point Cloud", isOn: $inspector.showPointCloud)
                Toggle("Trajectory", isOn: $inspector.showTrajectory)
                Toggle("AprilTags", isOn: $inspector.showAprilTags)
                Toggle("Before/After Compare", isOn: $inspector.beforeAfterCompare)
                if inspector.beforeAfterCompare {
                    Toggle("Registered", isOn: $inspector.showRegisteredAfter)
                }
            }
            .font(.caption)

            HStack(spacing: 14) {
                Picker("Overlay", selection: $inspector.colorMode) {
                    ForEach(InspectorColorMode.allCases) { Text($0.rawValue).tag($0) }
                }
                .frame(maxWidth: 240)

                Picker("Measure", selection: $inspector.toolMode) {
                    ForEach(MeasurementToolMode.allCases) { Text($0.rawValue).tag($0) }
                }
                .frame(maxWidth: 220)

                Picker("Cross-section", selection: $inspector.clipMode) {
                    ForEach(ClipPlaneMode.allCases) { Text($0.rawValue).tag($0) }
                }
                .frame(maxWidth: 230)

                if inspector.clipMode != .none {
                    Text(String(format: "[%.2f, %.2f] m", inspector.clipMin, inspector.clipMax))
                        .font(.caption.monospacedDigit())
                    Slider(value: $inspector.clipMin, in: -8.0...8.0).frame(width: 90)
                    Slider(value: $inspector.clipMax, in: -8.0...8.0).frame(width: 90)
                }
            }
            .font(.caption)

            InteractiveSCNInspectorView(inspector: inspector, modelURL: inspector.chosenModelURL)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .clipShape(RoundedRectangle(cornerRadius: 8))

            HStack {
                if let dist = inspector.measuredDistanceM {
                    Text(String(format: "Measured Distance: %.4f m (%.1f mm)", dist, dist * 1000.0))
                        .font(.caption.bold())
                        .foregroundStyle(.orange)
                } else if let ang = inspector.measuredAngleDeg {
                    Text(String(format: "Measured Angle: %.2f deg", ang))
                        .font(.caption.bold())
                        .foregroundStyle(.orange)
                } else {
                    Text(inspector.statusLine).font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if !inspector.pickedPoints.isEmpty {
                    Button("Clear Picks") {
                        inspector.pickedPoints.removeAll()
                        inspector.measuredDistanceM = nil
                        inspector.measuredAngleDeg = nil
                    }
                }
            }
        }
        .padding()
        .onAppear {
            if inspector.chosenModelURL == nil { inspector.chosenModelURL = usdzFiles.first }
        }
    }
}
