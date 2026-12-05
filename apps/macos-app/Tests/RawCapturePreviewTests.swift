import AppKit
import Foundation
import SceneKit

private func record(_ xyz: SIMD3<Float>, _ rgb: [UInt8]) -> Data {
    var data = Data()
    for value in [xyz.x, xyz.y, xyz.z] {
        var bits = value.bitPattern.littleEndian
        withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
    }
    data.append(contentsOf: rgb)
    return data
}

private func expectError(_ expected: CapturePreviewError, _ operation: () throws -> Void) {
    do {
        try operation()
        preconditionFailure("Expected \(expected)")
    } catch {
        precondition(error.localizedDescription == expected.localizedDescription, "Unexpected error: \(error)")
    }
}

@main
struct RawCapturePreviewTests {
    @MainActor static func main() async throws {
        let a = SIMD3<Float>(10, -2, 0.125)
        let b = SIMD3<Float>(12.25, 4, -3)
        let red = record(a, [255, 0, 0])
        let cloud = try CapturePointCloud(data: red + record(b, [0, 128, 255]))
        precondition(cloud.positions == [a, b], "Packed unaligned records must retain XYZ, scale, and axes")
        precondition(cloud.colors == [SIMD4(1, 0, 0, 1), SIMD4(0, Float(128) / 255, 1, 1)])
        precondition(cloud.center == SIMD3(11.125, 1, -1.4375))
        precondition(cloud.radius > 3.5 && cloud.radius < 3.6)
        expectError(.noDepth) { _ = try CapturePointCloud(data: Data()) }
        expectError(.invalidPoints) { _ = try CapturePointCloud(data: red.dropLast()) }
        expectError(.invalidPoints) { _ = try CapturePointCloud(data: record(SIMD3(.nan, 2, 3), [0, 0, 0])) }
        expectError(.invalidPoints) { _ = try CapturePointCloud(data: record(SIMD3(1, 2, .infinity), [0, 0, 0])) }
        expectError(.tooLarge) { _ = try CapturePointCloud(data: Data(count: CapturePointCloud.maxBytes + 15)) }
        let full = try CapturePointCloud(data: Data(count: CapturePointCloud.maxBytes))
        precondition(full.positions.count == 100_000 && full.radius == 0)

        let mixed = try CaptureCatalog(data: Data("""
            [{"name":"lidar.scanmerge","has_depth":true,"label":"LiDAR"},
             {"name":"broken.scanmerge","error":"Frame indices are not contiguous"},
             {"name":"rgb.scanmerge","has_depth":false}]
            """.utf8))
        precondition(mixed.depthCaptures.map(\.name) == ["lidar.scanmerge"])
        precondition(mixed.issues.map(\.name) == ["broken.scanmerge"])
        precondition(mixed.issues.first?.error == "Frame indices are not contiguous")
        expectError(.invalidResponse) {
            _ = try CaptureCatalog(data: Data(#"[{"name":"not-an-error.scanmerge"}]"#.utf8))
        }

        let url = try RawCapturePreviewClient.previewURL(for: "Room 1 ?#%.scanmerge")
        precondition(url.absoluteString == "http://127.0.0.1:8765/api/scans/Room%201%20%3F%23%25.scanmerge/preview")
        expectError(.invalidCaptureName) { _ = try RawCapturePreviewClient.previewURL(for: "../room.scanmerge") }
        expectError(.invalidCaptureName) { _ = try RawCapturePreviewClient.previewURL(for: ".stage.scanmerge") }
        let empty = RawCapturePreviewClient.responseError(status: 400, data: Data(#"{"detail":"No valid depth points; RGB-only sessions require photogrammetry"}"#.utf8))
        if case .noDepth = empty {} else { preconditionFailure("Studio's no-depth response is an empty state") }
        precondition(RawCapturePreviewClient.responseError(status: 404).localizedDescription.contains("404"))

        let view = CaptureCloudSceneView.makeView(cloud: cloud)
        let geometry = view.scene!.rootNode.childNodes.compactMap(\.geometry).first!
        precondition(geometry.element(at: 0).primitiveType == .point && geometry.element(at: 0).primitiveCount == 2)
        precondition(geometry.sources(for: .color).first?.vectorCount == 2)
        precondition(view.allowsCameraControl)
        let cameraNode = view.pointOfView!
        let camera = cameraNode.camera!
        let target = view.defaultCameraController.target
        precondition(target.x == 11.125 && target.y == 1 && target.z == -1.4375)
        let distance = Double(simd_distance(SIMD3(cameraNode.position.x, cameraNode.position.y, cameraNode.position.z),
                                            SIMD3(target.x, target.y, target.z)))
        precondition(distance * sin(Double(camera.fieldOfView) * .pi / 360) > cloud.radius)
        precondition(camera.zNear < distance - cloud.radius && camera.zFar > distance + cloud.radius)

        if CommandLine.arguments.contains("--render") {
            let pickCloud = try CapturePointCloud(data: record(SIMD3(0, 0.3, -3), [255, 0, 0])
                + record(SIMD3(0, 0.2, -2), [0, 255, 0]) + record(SIMD3(1, -0.5, 1), [0, 0, 255]))
            let picker = CaptureCloudSceneView.makeView(cloud: pickCloud) as! PointViewport
            picker.frame = CGRect(x: 0, y: 0, width: 320, height: 320)
            picker.pointOfView!.position = SCNVector3(0, 0, 0)
            picker.pointOfView!.eulerAngles = SCNVector3(0, 0, 0)
            picker.layoutSubtreeIfNeeded()
            _ = picker.snapshot()
            let front = picker.projectPoint(SCNVector3(0, 0.2, -2))
            precondition(picker.pointIndex(at: CGPoint(x: CGFloat(front.x), y: CGFloat(front.y))) == 1,
                         "Click must select the actual foreground sample, not the occluded one")
            precondition(picker.pointIndex(at: CGPoint(x: 10, y: 10)) == nil, "Empty space must not produce a sample")
            picker.updateMarkers([1])
            precondition(picker.scene!.rootNode.childNodes.last?.childNodes.first?.simdPosition == pickCloud.positions[1])
            picker.updateMarkers([])
            precondition(picker.scene!.rootNode.childNodes.last?.childNodes.isEmpty == true)

            let renderer = SCNRenderer(device: nil, options: nil)
            renderer.scene = view.scene
            renderer.pointOfView = cameraNode
            let image = renderer.snapshot(atTime: 0, with: CGSize(width: 320, height: 320), antialiasingMode: .none)
            let bitmap = NSBitmapImageRep(data: image.tiffRepresentation!)!
            let hasRed = (0..<bitmap.pixelsHigh).contains { y in
                (0..<bitmap.pixelsWide).contains { x in
                    guard let c = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB) else { return false }
                    return c.redComponent > 0.6 && c.greenComponent < 0.3 && c.blueComponent < 0.3
                }
            }
            precondition(hasRed, "Expected the offscreen snapshot to draw a red vertex")
            print("SceneKit offscreen render passed.")
        }

        if CommandLine.arguments.contains("--studio-smoke") {
            let captures = try await RawCapturePreviewClient.captures()
            guard let capture = captures.depthCaptures.first else { preconditionFailure("Studio has no LiDAR captures to smoke-test") }
            let preview = try await RawCapturePreviewClient.pointCloud(for: capture.name)
            precondition(!preview.positions.isEmpty)
            print("Local Studio read-only smoke passed: \(preview.positions.count) sampled points in first capture.")
        }
        print("Raw capture preview checks passed.")
    }
}
