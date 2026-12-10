import ARKit
import SceneKit
import SwiftUI
import UIKit
import simd

// MARK: - SceneKit 3D Room Coverage Mesh Builder

enum RoomPalette {
    static let red = UIColor(red: 0.95, green: 0.24, blue: 0.24, alpha: 1.0)
    static let yellow = UIColor(red: 1.0, green: 0.78, blue: 0.14, alpha: 1.0)
    static let green = UIColor(red: 0.20, green: 0.85, blue: 0.42, alpha: 1.0)
    static let blue = UIColor(red: 0.20, green: 0.62, blue: 1.0, alpha: 1.0)
    static let gray = UIColor(white: 0.58, alpha: 0.65)
    static let wireframe = UIColor(white: 0.95, alpha: 0.55)
    static let landmarkPending = UIColor.systemCyan
    static let landmarkSelected = UIColor.systemBlue
    static let landmarkMatched = UIColor.systemMint
    static let annotationPin = UIColor.systemOrange
    static let cameraIndicator = UIColor(red: 0.25, green: 0.65, blue: 1.0, alpha: 1.0)
}

enum RoomSceneBuilder {
    static func buildPatchBuckets(
        patches: [RoomSurfacePatch],
        unknownRegions: [RoomSurfacePatch] = [],
        alpha: CGFloat,
        doubleSided: Bool
    ) -> (red: SCNGeometry?, yellow: SCNGeometry?, green: SCNGeometry?, blue: SCNGeometry?, gray: SCNGeometry?) {
        var rPatches: [RoomSurfacePatch] = []
        var yPatches: [RoomSurfacePatch] = []
        var gPatches: [RoomSurfacePatch] = []
        var bPatches: [RoomSurfacePatch] = []
        rPatches.reserveCapacity(patches.count)
        for p in patches {
            if p.isCurrentCaptureRegion && p.state != .green {
                bPatches.append(p)
                continue
            }
            switch p.state {
            case .red: rPatches.append(p)
            case .yellow: yPatches.append(p)
            case .green: gPatches.append(p)
            case .blue: bPatches.append(p)
            case .gray: break
            }
        }
        return (
            makeQuadMesh(rPatches, color: RoomPalette.red.withAlphaComponent(alpha), doubleSided: doubleSided),
            makeQuadMesh(yPatches, color: RoomPalette.yellow.withAlphaComponent(alpha), doubleSided: doubleSided),
            makeQuadMesh(gPatches, color: RoomPalette.green.withAlphaComponent(alpha), doubleSided: doubleSided),
            makeQuadMesh(bPatches, color: RoomPalette.blue.withAlphaComponent(min(0.95, alpha + 0.15)), doubleSided: doubleSided),
            makeQuadMesh(unknownRegions, color: RoomPalette.gray.withAlphaComponent(min(0.55, alpha)), doubleSided: true)
        )
    }

    private static func makeQuadMesh(_ list: [RoomSurfacePatch], color: UIColor, doubleSided: Bool) -> SCNGeometry? {
        guard !list.isEmpty else { return nil }
        var vertices: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(list.count * 4)
        normals.reserveCapacity(list.count * 4)
        indices.reserveCapacity(list.count * 6)

        for p in list {
            let base = UInt32(vertices.count)
            // Inset slightly by ~4 mm per corner so grid lines stay visible.
            let c = p.center
            let inset: Float = 0.96
            vertices.append(c + (p.c0 - c) * inset)
            vertices.append(c + (p.c1 - c) * inset)
            vertices.append(c + (p.c2 - c) * inset)
            vertices.append(c + (p.c3 - c) * inset)
            normals.append(p.normal); normals.append(p.normal); normals.append(p.normal); normals.append(p.normal)
            indices.append(base); indices.append(base + 1); indices.append(base + 2)
            indices.append(base); indices.append(base + 2); indices.append(base + 3)
        }

        let vSrc = SCNGeometrySource(
            data: vertices.withUnsafeBytes { Data($0) }, semantic: .vertex,
            vectorCount: vertices.count, usesFloatComponents: true, componentsPerVector: 3,
            bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0, dataStride: MemoryLayout<SIMD3<Float>>.stride
        )
        let nSrc = SCNGeometrySource(
            data: normals.withUnsafeBytes { Data($0) }, semantic: .normal,
            vectorCount: normals.count, usesFloatComponents: true, componentsPerVector: 3,
            bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0, dataStride: MemoryLayout<SIMD3<Float>>.stride
        )
        let elem = SCNGeometryElement(
            data: indices.withUnsafeBytes { Data($0) }, primitiveType: .triangles,
            primitiveCount: indices.count / 3, bytesPerIndex: MemoryLayout<UInt32>.size
        )
        let mat = SCNMaterial()
        mat.lightingModel = .constant
        mat.diffuse.contents = color
        mat.isDoubleSided = doubleSided
        mat.transparency = color.cgColor.alpha
        mat.writesToDepthBuffer = color.cgColor.alpha > 0.75
        let geo = SCNGeometry(sources: [vSrc, nSrc], elements: [elem])
        geo.materials = [mat]
        return geo
    }

    static func buildWireframe(geometry: RoomGeometryModel) -> SCNGeometry? {
        var verts: [SIMD3<Float>] = []
        var indices: [UInt32] = []

        func addBox(p0: SIMD3<Float>, p1: SIMD3<Float>, p2: SIMD3<Float>, p3: SIMD3<Float>,
                    q0: SIMD3<Float>, q1: SIMD3<Float>, q2: SIMD3<Float>, q3: SIMD3<Float>) {
            let b = UInt32(verts.count)
            verts.append(contentsOf: [p0, p1, p2, p3, q0, q1, q2, q3])
            let pairs: [(UInt32, UInt32)] = [
                (0,1),(1,2),(2,3),(3,0),
                (4,5),(5,6),(6,7),(7,4),
                (0,4),(1,5),(2,6),(3,7),
            ]
            for (i, j) in pairs { indices.append(b + i); indices.append(b + j) }
        }

        for w in geometry.buildWallSegments() {
            let u = SIMD3<Double>(w.unitDirXZ.x, 0, w.unitDirXZ.y)
            let n = SIMD3<Double>(w.unitNormalXZ.x, 0, w.unitNormalXZ.y) * (0.5 * w.thickness)
            let s = SIMD3<Double>(w.startXZ.x, w.yBottom, w.startXZ.y)
            let e = s + u * w.length
            let h = SIMD3<Double>(0, w.yTop - w.yBottom, 0)
            addBox(
                p0: SIMD3<Float>(s - n), p1: SIMD3<Float>(e - n), p2: SIMD3<Float>(e + n), p3: SIMD3<Float>(s + n),
                q0: SIMD3<Float>(s - n + h), q1: SIMD3<Float>(e - n + h), q2: SIMD3<Float>(e + n + h), q3: SIMD3<Float>(s + n + h)
            )
        }

        for o in geometry.buildObjectVolumes() {
            let u = o.axisU * (0.5 * o.size.x)
            let w = o.axisW * (0.5 * o.size.z)
            let h = SIMD3<Double>(0, o.size.y, 0)
            let c = o.center
            addBox(
                p0: SIMD3<Float>(c - u - w), p1: SIMD3<Float>(c + u - w), p2: SIMD3<Float>(c + u + w), p3: SIMD3<Float>(c - u + w),
                q0: SIMD3<Float>(c - u - w + h), q1: SIMD3<Float>(c + u - w + h), q2: SIMD3<Float>(c + u + w + h), q3: SIMD3<Float>(c - u + w + h)
            )
        }

        guard !indices.isEmpty else { return nil }
        let src = SCNGeometrySource(
            data: verts.withUnsafeBytes { Data($0) }, semantic: .vertex,
            vectorCount: verts.count, usesFloatComponents: true, componentsPerVector: 3,
            bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0, dataStride: MemoryLayout<SIMD3<Float>>.stride
        )
        let elem = SCNGeometryElement(
            data: indices.withUnsafeBytes { Data($0) }, primitiveType: .line,
            primitiveCount: indices.count / 2, bytesPerIndex: MemoryLayout<UInt32>.size
        )
        let mat = SCNMaterial()
        mat.lightingModel = .constant
        mat.diffuse.contents = RoomPalette.wireframe
        let geo = SCNGeometry(sources: [src], elements: [elem])
        geo.materials = [mat]
        return geo
    }

    static func syncLandmarksAndAnnotations(
        into container: SCNNode,
        landmarks: [CalibrationLandmark],
        activeTarget: CalibrationLandmark?,
        matchedPairs: [CalibrationPair],
        annotations: [RoomGeometryModel.Annotation],
        showLandmarks: Bool
    ) {
        container.childNodes.forEach { $0.removeFromParentNode() }
        let matchedIDs = Set(matchedPairs.map { $0.landmark.id })
        if showLandmarks {
            for lm in landmarks {
                let isSel = (lm.id == activeTarget?.id)
                let isMatched = matchedIDs.contains(lm.id)
                if isSel { continue } // Drawn by activeTarget beacon below
                let node: SCNNode
                let mat = SCNMaterial()
                mat.lightingModel = .constant
                if lm.kind == .aprilTag {
                    let box = SCNBox(width: 0.16, height: 0.16, length: 0.05, chamferRadius: 0.01)
                    mat.diffuse.contents = isMatched ? RoomPalette.landmarkMatched : UIColor.systemTeal
                    box.materials = [mat]
                    node = SCNNode(geometry: box)
                } else {
                    let sphere = SCNSphere(radius: isMatched ? 0.10 : 0.065)
                    mat.diffuse.contents = isMatched ? RoomPalette.landmarkMatched : RoomPalette.landmarkPending
                    sphere.materials = [mat]
                    node = SCNNode(geometry: sphere)
                }
                node.name = "landmark:\(lm.id)"
                node.position = SCNVector3(Float(lm.positionPlan.x), Float(lm.positionPlan.y), Float(lm.positionPlan.z))
                container.addChildNode(node)
            }
            for pair in matchedPairs where !landmarks.contains(where: { $0.id == pair.landmark.id }) {
                let sphere = SCNSphere(radius: 0.11)
                let mat = SCNMaterial()
                mat.lightingModel = .constant
                mat.diffuse.contents = RoomPalette.landmarkMatched
                sphere.materials = [mat]
                let node = SCNNode(geometry: sphere)
                node.position = SCNVector3(Float(pair.landmark.positionPlan.x), Float(pair.landmark.positionPlan.y), Float(pair.landmark.positionPlan.z))
                container.addChildNode(node)
            }
            if let target = activeTarget {
                let targetMat = SCNMaterial()
                targetMat.lightingModel = .constant
                targetMat.diffuse.contents = UIColor.systemPink
                let sphere = SCNSphere(radius: 0.14)
                sphere.materials = [targetMat]
                let beacon = SCNNode(geometry: sphere)
                beacon.position = SCNVector3(Float(target.positionPlan.x), Float(target.positionPlan.y), Float(target.positionPlan.z))

                let ringMat = SCNMaterial()
                ringMat.lightingModel = .constant
                ringMat.diffuse.contents = UIColor.systemYellow
                let torus = SCNTorus(ringRadius: 0.26, pipeRadius: 0.025)
                torus.materials = [ringMat]
                let ringNode = SCNNode(geometry: torus)
                beacon.addChildNode(ringNode)

                let pole = SCNCylinder(radius: 0.018, height: 0.65)
                pole.materials = [ringMat]
                let poleNode = SCNNode(geometry: pole)
                poleNode.position = SCNVector3(0, 0.35, 0)
                beacon.addChildNode(poleNode)
                container.addChildNode(beacon)
            }
        }
        for ann in annotations where ann.position_m.count >= 3 {
            let pin = SCNCone(topRadius: 0.0, bottomRadius: 0.07, height: 0.18)
            let mat = SCNMaterial()
            mat.lightingModel = .constant
            mat.diffuse.contents = RoomPalette.annotationPin
            pin.materials = [mat]
            let node = SCNNode(geometry: pin)
            node.name = "annotation:\(ann.id)"
            node.position = SCNVector3(Float(ann.position_m[0]), Float(ann.position_m[1]) + 0.09, Float(ann.position_m[2]))
            node.eulerAngles.x = .pi
            container.addChildNode(node)
        }
    }

    static func syncSessionPins(into container: SCNNode, pairs: [CalibrationPair]) {
        container.childNodes.forEach { $0.removeFromParentNode() }
        for pair in pairs {
            let mat = SCNMaterial()
            mat.lightingModel = .constant
            mat.diffuse.contents = pair.tagID != nil ? UIColor.systemTeal : RoomPalette.landmarkMatched
            let sphere = SCNSphere(radius: 0.045)
            sphere.materials = [mat]
            let node = SCNNode(geometry: sphere)
            node.position = SCNVector3(Float(pair.sessionPoint.x), Float(pair.sessionPoint.y), Float(pair.sessionPoint.z))
            container.addChildNode(node)
        }
    }

    static func float4x4(from m: simd_double4x4) -> simd_float4x4 {
        simd_float4x4(
            SIMD4<Float>(Float(m.columns.0.x), Float(m.columns.0.y), Float(m.columns.0.z), Float(m.columns.0.w)),
            SIMD4<Float>(Float(m.columns.1.x), Float(m.columns.1.y), Float(m.columns.1.z), Float(m.columns.1.w)),
            SIMD4<Float>(Float(m.columns.2.x), Float(m.columns.2.y), Float(m.columns.2.z), Float(m.columns.2.w)),
            SIMD4<Float>(Float(m.columns.3.x), Float(m.columns.3.y), Float(m.columns.3.z), Float(m.columns.3.w))
        )
    }
}

// MARK: - Interactive Full 3D Room Overview (Red = Missing, Yellow = Needs Angle, Green = Scanned)

struct RoomOverview3DView: UIViewRepresentable {
    @ObservedObject var guide: RoomGuidanceSession
    var onSelectLandmark: (String) -> Void
    var onPickPoint3D: (SIMD3<Double>) -> Void
    var onTapMismatchPoint: (SIMD3<Double>) -> Void

    final class Coordinator: NSObject {
        var isPickingCalibration: Bool
        var onSelectLandmark: (String) -> Void
        var onPickPoint3D: (SIMD3<Double>) -> Void
        var onTapMismatchPoint: (SIMD3<Double>) -> Void
        let rootRoomNode = SCNNode()
        let wireNode = SCNNode()
        let redNode = SCNNode()
        let yellowNode = SCNNode()
        let greenNode = SCNNode()
        let blueNode = SCNNode()
        let grayNode = SCNNode()
        let markersNode = SCNNode()
        let cameraMarkerNode = SCNNode()
        var lastGeometryKey: String?
        var lastRevision = -1
        var lastLandmarkKey: String = ""
        weak var scnView: SCNView?

        init(isPickingCalibration: Bool,
             onSelectLandmark: @escaping (String) -> Void,
             onPickPoint3D: @escaping (SIMD3<Double>) -> Void,
             onTapMismatchPoint: @escaping (SIMD3<Double>) -> Void) {
            self.isPickingCalibration = isPickingCalibration
            self.onSelectLandmark = onSelectLandmark
            self.onPickPoint3D = onPickPoint3D
            self.onTapMismatchPoint = onTapMismatchPoint
        }

        @objc func handleTap(_ recognizer: UITapGestureRecognizer) {
            guard let view = scnView else { return }
            let loc = recognizer.location(in: view)
            let hits = view.hitTest(loc, options: [.searchMode: SCNHitTestSearchMode.all.rawValue])
            guard !hits.isEmpty else { return }
            if let landmarkHit = hits.first(where: { $0.node.name?.hasPrefix("landmark:") == true }),
               let name = landmarkHit.node.name {
                let id = String(name.dropFirst("landmark:".count))
                onSelectLandmark(id)
                return
            }
            if let hit = hits.first(where: { $0.node !== cameraMarkerNode }) {
                let wc = hit.worldCoordinates
                let pt = SIMD3<Double>(Double(wc.x), Double(wc.y), Double(wc.z))
                if isPickingCalibration {
                    onPickPoint3D(pt)
                } else {
                    onTapMismatchPoint(pt)
                }
            }
        }
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(isPickingCalibration: guide.isPickingCalibration || !guide.isCalibrated,
                    onSelectLandmark: onSelectLandmark,
                    onPickPoint3D: onPickPoint3D,
                    onTapMismatchPoint: onTapMismatchPoint)
    }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        let scene = SCNScene()
        view.scene = scene
        view.backgroundColor = UIColor(red: 0.06, green: 0.07, blue: 0.09, alpha: 1.0)
        view.allowsCameraControl = true
        view.autoenablesDefaultLighting = false

        let c = context.coordinator
        c.scnView = view
        c.rootRoomNode.addChildNode(c.redNode)
        c.rootRoomNode.addChildNode(c.yellowNode)
        c.rootRoomNode.addChildNode(c.greenNode)
        c.rootRoomNode.addChildNode(c.blueNode)
        c.rootRoomNode.addChildNode(c.grayNode)
        c.rootRoomNode.addChildNode(c.wireNode)
        c.rootRoomNode.addChildNode(c.markersNode)
        scene.rootNode.addChildNode(c.rootRoomNode)

        let body = SCNSphere(radius: 0.14)
        let mat = SCNMaterial()
        mat.lightingModel = .constant
        mat.diffuse.contents = RoomPalette.cameraIndicator
        body.materials = [mat]
        c.cameraMarkerNode.geometry = body
        let nose = SCNCone(topRadius: 0.0, bottomRadius: 0.10, height: 0.25)
        nose.materials = [mat]
        let noseNode = SCNNode(geometry: nose)
        noseNode.position = SCNVector3(0, 0, -0.22)
        noseNode.eulerAngles.x = -.pi / 2
        c.cameraMarkerNode.addChildNode(noseNode)
        c.cameraMarkerNode.isHidden = true
        scene.rootNode.addChildNode(c.cameraMarkerNode)

        let tap = UITapGestureRecognizer(target: c, action: #selector(Coordinator.handleTap(_:)))
        view.addGestureRecognizer(tap)
        return view
    }

    func updateUIView(_ uiView: SCNView, context: Context) {
        let c = context.coordinator
        c.isPickingCalibration = guide.isPickingCalibration || !guide.isCalibrated
        c.onSelectLandmark = onSelectLandmark
        c.onPickPoint3D = onPickPoint3D
        c.onTapMismatchPoint = onTapMismatchPoint

        let geom = guide.loadedGeometry
        let geomKey = geom.map { "\($0.name):\($0.walls.count):\($0.objects?.count ?? 0)" }
        if geomKey != c.lastGeometryKey {
            c.lastGeometryKey = geomKey
            c.wireNode.geometry = geom.flatMap { RoomSceneBuilder.buildWireframe(geometry: $0) }
            c.lastRevision = -1

            // Frame orbital camera cleanly above the room bounds.
            if let b = geom?.bounds, b.count >= 4, let cam = uiView.pointOfView {
                let cx = Float(0.5 * (b[0] + b[2]))
                let cz = Float(0.5 * (b[1] + b[3]))
                let span = Float(max(3.0, max(b[2] - b[0], b[3] - b[1])))
                let y = Float(geom?.floorY ?? 0.0)
                cam.position = SCNVector3(cx, y + span * 0.95, cz + span * 0.85)
                cam.look(at: SCNVector3(cx, y + 0.8, cz))
            }
        }

        let rev = guide.coverageSummary.revision
        if rev != c.lastRevision, let cov = guide.coverage {
            c.lastRevision = rev
            let buckets = RoomSceneBuilder.buildPatchBuckets(
                patches: cov.patches,
                unknownRegions: cov.unknownRegions,
                alpha: 0.90,
                doubleSided: true
            )
            c.redNode.geometry = buckets.red
            c.yellowNode.geometry = buckets.yellow
            c.greenNode.geometry = buckets.green
            c.blueNode.geometry = buckets.blue
            c.grayNode.geometry = buckets.gray
        }

        let activeKey = guide.activePlanTarget.map { "\($0.id):\(Int($0.positionPlan.x*100)),\(Int($0.positionPlan.y*100)),\(Int($0.positionPlan.z*100))" } ?? ""
        let lKey = "\(activeKey)|\(guide.calibrationPairs.count)|\(guide.annotations.count)|\(guide.isCalibrated)|\(guide.isPickingCalibration)"
        if lKey != c.lastLandmarkKey {
            c.lastLandmarkKey = lKey
            RoomSceneBuilder.syncLandmarksAndAnnotations(
                into: c.markersNode,
                landmarks: guide.landmarks,
                activeTarget: guide.activePlanTarget,
                matchedPairs: guide.calibrationPairs,
                annotations: guide.annotations,
                showLandmarks: guide.isPickingCalibration || !guide.isCalibrated
            )
        }

        if let pose = guide.cameraPosePlan {
            c.cameraMarkerNode.isHidden = false
            c.cameraMarkerNode.simdTransform = RoomSceneBuilder.float4x4(from: pose)
        } else {
            c.cameraMarkerNode.isHidden = true
        }
    }
}

// MARK: - Picker & Mismatch Sheets

struct RoomGeometryPickerSheet: View {
    @Environment(\.dismiss) private var dismiss
    @ObservedObject var guide: RoomGuidanceSession
    @ObservedObject var transfer: AutoTransferManager

    var body: some View {
        NavigationStack {
            List {
                if guide.isBusy {
                    HStack { ProgressView(); Text("Loading from Mac Studio…").font(.caption) }
                }
                if let note = guide.statusNote {
                    Text(note).font(.caption).foregroundStyle(.secondary)
                }
                Section("3D Room Geometries on Mac") {
                    if guide.availableGeometries.isEmpty {
                        Text("No generated room geometry (.plan.json / .roomplan.json) found.").font(.caption).foregroundStyle(.secondary)
                    } else {
                        ForEach(guide.availableGeometries) { item in
                            Button {
                                Task {
                                    await guide.loadGeometry(named: item.name, using: transfer)
                                    if guide.loadedGeometry != nil { dismiss() }
                                }
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(item.stem).font(.subheadline.weight(.semibold))
                                    Text("\(item.wall_count) walls • \(item.object_count) furniture • \(item.annotation_count) flagged (\(item.kind))")
                                        .font(.caption2).foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                }
                if guide.hasGeometry {
                    Section {
                        Button("Unload 3D Room Geometry", role: .destructive) {
                            guide.clearGeometry()
                            dismiss()
                        }
                    }
                }
            }
            .navigationTitle("Studio Room Geometry 3D")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
                ToolbarItem(placement: .primaryAction) {
                    Button("Refresh") { Task { await guide.refreshList(using: transfer) } }
                }
            }
            .task { await guide.refreshList(using: transfer) }
        }
    }
}

struct MismatchDraft: Identifiable {
    let id = UUID()
    let positionPlan: SIMD3<Double>
    let targetKind: String
    let targetID: String?
}

struct MismatchAnnotationSheet: View {
    @Environment(\.dismiss) private var dismiss
    let draft: MismatchDraft
    @ObservedObject var guide: RoomGuidanceSession
    @ObservedObject var transfer: AutoTransferManager
    let sessionID: String?

    @State private var note = ""
    private let presets = ["Wall shifted / angle off", "Missing wall / door", "Furniture moved / wrong size", "Extra physical object"]

    var body: some View {
        NavigationStack {
            Form {
                Section("Target location (plan coordinates)") {
                    Text(String(format: "[%@] (%.2f, %.2f, %.2f) m", draft.targetKind, draft.positionPlan.x, draft.positionPlan.y, draft.positionPlan.z))
                        .font(.caption.monospaced())
                }
                Section("Issue description") {
                    ForEach(presets, id: \.self) { p in
                        Button(p) { note = p }
                            .foregroundStyle(note == p ? .orange : .primary)
                    }
                    TextField("Custom note for Studio", text: $note)
                }
                Section {
                    Button("Send correction mark to Studio") {
                        let text = note.trimmingCharacters(in: .whitespacesAndNewlines)
                        let finalNote = text.isEmpty ? "Needs geometry correction" : text
                        Task {
                            await guide.submitMismatch(
                                positionPlan: draft.positionPlan,
                                kind: draft.targetKind,
                                targetID: draft.targetID,
                                note: finalNote,
                                sessionID: sessionID,
                                using: transfer
                            )
                            dismiss()
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.orange)
                    .disabled(guide.isBusy)
                }
            }
            .navigationTitle("Flag Mismatch")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
            }
        }
    }
}
