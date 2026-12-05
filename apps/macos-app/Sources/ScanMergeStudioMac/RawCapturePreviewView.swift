import AppKit
import SceneKit
import SwiftUI
import simd

struct RawCapturePreviewView: View {
    private enum CatalogState {
        case loading, available(CaptureCatalog), failed(String)
    }

    @State private var catalog = CatalogState.loading
    @State private var selectedName: String?
    @State private var refreshID = UUID()

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Raw LiDAR · Local Studio captures").font(.headline)
                Spacer()
                Button("Refresh Captures") {
                    catalog = .loading
                    refreshID = UUID()
                }
            }
            switch catalog {
            case .loading:
                ProgressView("Loading captures from Studio…").frame(maxWidth: .infinity, maxHeight: .infinity)
            case .failed(let reason):
                ContentUnavailableView("Could Not Load Captures", systemImage: "exclamationmark.triangle",
                                       description: Text(reason))
            case .available(let result):
                if !result.issues.isEmpty {
                    DisclosureGroup("\(result.issues.count) capture package(s) could not be read") {
                        ScrollView {
                            VStack(alignment: .leading, spacing: 4) {
                                ForEach(result.issues) { issue in
                                    Text("\(issue.name): \(issue.error)").textSelection(.enabled)
                                }
                            }.frame(maxWidth: .infinity, alignment: .leading)
                        }.frame(maxHeight: 100)
                    }.font(.caption)
                }
                if result.depthCaptures.isEmpty {
                    ContentUnavailableView("No LiDAR Captures", systemImage: "viewfinder",
                                           description: Text("Local Studio has no readable captures with depth."))
                } else {
                    Picker("Capture", selection: $selectedName) {
                        ForEach(result.depthCaptures) { capture in
                            Text(capture.label.map { "\($0) — \(capture.name)" } ?? capture.name).tag(Optional(capture.name))
                        }
                    }
                    if let selectedName {
                        // Changing captures destroys the old viewport and cancels its request immediately.
                        CaptureCloudPane(name: selectedName).id(selectedName)
                    }
                }
            }
        }
        .task(id: refreshID) { await loadCaptures() }
    }

    @MainActor private func loadCaptures() async {
        let requested = refreshID
        do {
            let result = try await RawCapturePreviewClient.captures()
            guard !Task.isCancelled, requested == refreshID else { return }
            if !result.depthCaptures.contains(where: { $0.name == selectedName }) {
                selectedName = result.depthCaptures.first?.name
            }
            catalog = .available(result)
        } catch {
            guard !Task.isCancelled, requested == refreshID else { return }
            catalog = .failed(error.localizedDescription)
        }
    }
}

private struct CaptureCloudPane: View {
    private enum PreviewState {
        case loading, cloud(CapturePointCloud), empty, failed(String)
    }

    let name: String
    @State private var state = PreviewState.loading
    @State private var requestID = UUID()
    @State private var fitID = UUID()

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            switch state {
            case .loading:
                ProgressView("Loading sampled LiDAR points…").frame(maxWidth: .infinity, maxHeight: .infinity)
            case .empty:
                ContentUnavailableView("No Valid LiDAR Points", systemImage: "viewfinder",
                                       description: Text("Studio found no valid depth points in this capture."))
            case .failed(let reason):
                VStack {
                    ContentUnavailableView("Preview Unavailable", systemImage: "exclamationmark.triangle",
                                           description: Text(reason))
                    Button("Retry Preview") {
                        state = .loading
                        requestID = UUID()
                    }
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
            case .cloud(let cloud):
                HStack {
                    Text("\(cloud.positions.count.formatted()) sampled points · Drag to orbit, scroll to zoom")
                        .font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Fit View") { fitID = UUID() }
                }
                CaptureCloudSceneView(cloud: cloud).id(fitID)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
            }
        }
        .task(id: requestID) { await loadCloud() }
    }

    @MainActor private func loadCloud() async {
        let requested = requestID
        do {
            let cloud = try await RawCapturePreviewClient.pointCloud(for: name)
            guard !Task.isCancelled, requested == requestID else { return }
            state = .cloud(cloud)
        } catch {
            guard !Task.isCancelled, requested == requestID else { return }
            if case CapturePreviewError.noDepth = error { state = .empty }
            else { state = .failed(error.localizedDescription) }
        }
    }
}

struct CaptureCloudSceneView: NSViewRepresentable {
    let cloud: CapturePointCloud
    var pickedIndices: [Int] = []
    var onPick: ((Int?) -> Void)? = nil

    func makeNSView(context: Context) -> SCNView {
        Self.makeView(cloud: cloud)
    }

    func updateNSView(_ view: SCNView, context: Context) {
        // A new cloud or Fit View creates a view; changing picks preserves orbit.
        guard let viewport = view as? PointViewport else { return }
        viewport.onPick = onPick
        viewport.updateMarkers(pickedIndices)
    }

    @MainActor static func makeView(cloud: CapturePointCloud) -> SCNView {
        let view = PointViewport()
        view.cloud = cloud
        let scene = SCNScene()
        scene.rootNode.addChildNode(SCNNode(geometry: geometry(cloud)))

        let cameraNode = SCNNode()
        let camera = SCNCamera()
        camera.fieldOfView = 45
        // Fit a bounding sphere to the narrow side of the viewport, with room for clipping and orbit.
        let distance = max(cloud.radius, 0.05) * 1.15 / sin(Double(camera.fieldOfView) * .pi / 360)
        camera.zNear = max(0.001, distance * 0.001)
        camera.zFar = distance * 20
        cameraNode.camera = camera
        let eye = cloud.center + SIMD3<Double>(0.48, 0.36, 0.80) * distance
        cameraNode.position = SCNVector3(Float(eye.x), Float(eye.y), Float(eye.z))
        let target = SCNVector3(Float(cloud.center.x), Float(cloud.center.y), Float(cloud.center.z))
        cameraNode.look(at: target)
        scene.rootNode.addChildNode(cameraNode)

        view.scene = scene
        view.backgroundColor = NSColor(red: 0.05, green: 0.07, blue: 0.09, alpha: 1)
        view.pointOfView = cameraNode
        view.allowsCameraControl = true
        view.defaultCameraController.interactionMode = .orbitTurntable
        view.defaultCameraController.automaticTarget = false
        view.defaultCameraController.target = target
        return view
    }

    private static func geometry(_ cloud: CapturePointCloud) -> SCNGeometry {
        func source<T>(_ values: [T], semantic: SCNGeometrySource.Semantic, components: Int) -> SCNGeometrySource {
            let data = values.withUnsafeBytes { Data($0) }
            return SCNGeometrySource(data: data, semantic: semantic, vectorCount: values.count,
                                     usesFloatComponents: true, componentsPerVector: components,
                                     bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
                                     dataStride: MemoryLayout<T>.stride)
        }
        let element = SCNGeometryElement(indices: (0..<cloud.positions.count).map(UInt32.init), primitiveType: .point)
        element.pointSize = 0.005
        element.minimumPointScreenSpaceRadius = 1.5
        element.maximumPointScreenSpaceRadius = 3
        let geometry = SCNGeometry(sources: [source(cloud.positions, semantic: .vertex, components: 3),
                                             source(cloud.colors, semantic: .color, components: 4)], elements: [element])
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = NSColor.white
        geometry.materials = [material]
        return geometry
    }
}

final class PointViewport: SCNView {
    var cloud: CapturePointCloud?
    var onPick: ((Int?) -> Void)?
    private var marked: [Int] = []
    private let markerLayer = SCNNode()

    override func mouseDown(with event: NSEvent) {
        guard event.modifierFlags.contains(.option), let onPick else {
            super.mouseDown(with: event)
            return
        }
        let click = convert(event.locationInWindow, from: nil)
        // SceneKit's macOS viewport uses a lower-left origin.
        onPick(pointIndex(at: CGPoint(x: click.x - bounds.minX,
                                     y: isFlipped ? bounds.maxY - click.y : click.y - bounds.minY)))
    }

    func pointIndex(at click: CGPoint) -> Int? {
        guard let cloud, let camera = pointOfView?.presentation else { return nil }
        var best: (index: Int, depth: Float, squaredDistance: CGFloat)?
        for (index, point) in cloud.positions.enumerated() {
            let projected = projectPoint(SCNVector3(point.x, point.y, point.z))
            guard projected.z > 0, projected.z < 1 else { continue }
            let dx = CGFloat(projected.x) - click.x, dy = CGFloat(projected.y) - click.y
            let d2 = dx * dx + dy * dy
            guard d2 <= 9 else { continue }
            // Resolve overlapping splats to a visible front sample. Don't
            // unproject empty space or interpolate between observations.
            let offset = point - camera.simdWorldPosition
            let depth = simd_dot(offset, camera.simdWorldFront)
            guard depth > 0 else { continue }
            if let best, depth > best.depth || (depth == best.depth && d2 >= best.squaredDistance) { continue }
            best = (index, depth, d2)
        }
        return best?.index
    }

    func updateMarkers(_ indices: [Int]) {
        guard indices != marked, let cloud, let scene else { return }
        marked = indices
        if markerLayer.parent == nil { scene.rootNode.addChildNode(markerLayer) }
        markerLayer.childNodes.forEach { $0.removeFromParentNode() }
        let size = CGFloat(max(0.012, cloud.radius * 0.012))
        let palette: [NSColor] = [.systemYellow, .systemTeal, .systemPink, .systemGreen, .systemOrange, .systemPurple]
        for (i, index) in indices.enumerated() where cloud.positions.indices.contains(index) {
            let marker = SCNNode()
            marker.simdPosition = cloud.positions[index]
            marker.constraints = [SCNBillboardConstraint()]
            let sphere = SCNSphere(radius: size * 0.45)
            let label = SCNText(string: "\(i + 1)", extrusionDepth: 0)
            label.font = NSFont.monospacedDigitSystemFont(ofSize: 1, weight: .bold)
            let text = SCNNode(geometry: label)
            text.scale = SCNVector3(Float(size * 1.5), Float(size * 1.5), Float(size * 1.5))
            text.position = SCNVector3(Float(size * 0.6), Float(size * 0.3), 0)
            let material = SCNMaterial()
            material.lightingModel = .constant
            material.diffuse.contents = palette[i % palette.count]
            // Diagnostic overlays make the chosen points visible even on dense surfaces.
            material.readsFromDepthBuffer = false
            material.writesToDepthBuffer = false
            sphere.materials = [material]
            label.materials = [material]
            let dot = SCNNode(geometry: sphere)
            dot.renderingOrder = 100
            text.renderingOrder = 101
            marker.addChildNode(dot)
            marker.addChildNode(text)
            markerLayer.addChildNode(marker)
        }
    }

    override func layout() {
        super.layout()
        pointOfView?.camera?.projectionDirection = bounds.width < bounds.height ? .horizontal : .vertical
    }
}
