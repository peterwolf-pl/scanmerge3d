import Foundation

struct FloorPlanWall: Decodable, Identifiable {
    let id: String
    let start: [Double]
    let end: [Double]
    let thickness: Double
    let height: Double
    let story: Int
}

struct FloorPlanPiece: Decodable, Identifiable {
    let wall_id: String
    let start: [Double]
    let end: [Double]
    let thickness: Double
    let story: Int
    var id: String { "\(wall_id)-\(start.first ?? 0)-\(start.last ?? 0)-\(end.first ?? 0)" }
}

struct FloorPlanOpening: Decodable, Identifiable {
    let id: String
    let wall_id: String
    let position: Double
    let width: Double
    let height: Double
    let hinge_left: Bool?
    let opens_inward: Bool?
}

struct FloorPlanPolygon: Decodable, Identifiable {
    let id: String
    let polygon: [[Double]]
    let story: Int
}

struct FloorPlanSection: Decodable, Identifiable {
    let label: String
    let center: [Double]
    let story: Int
    var id: String { "\(story)-\(label)-\(center.first ?? 0)-\(center.last ?? 0)" }
}

struct FloorPlanObject: Decodable, Identifiable {
    let id: String
    let category: String
    let center: [Double]
    let corners: [[Double]]
    let size: [Double]
    let yaw_rad: Double
}

struct FloorPlanMetrics: Decodable {
    let wall_count: Int
    let door_count: Int
    let window_count: Int
    let opening_count: Int
    let object_count: Int?
    let total_wall_length_m: Double
    let floor_area_m2: Double
    let dominant_angle_deg: Double
}

struct FloorPlanMetadata: Decodable {
    let source: String?
    let coordinate_status: String?
    let straightened: Bool?
    let dominant_angle_deg: Double?
}

struct FloorPlanDocument: Decodable {
    let walls: [FloorPlanWall]
    let doors: [FloorPlanOpening]
    let windows: [FloorPlanOpening]
    let openings: [FloorPlanOpening]
    let floors: [FloorPlanPolygon]
    let sections: [FloorPlanSection]
    let objects: [FloorPlanObject]?
    let wall_pieces: [FloorPlanPiece]
    let bounds: [Double]
    let metrics: FloorPlanMetrics
    let metadata: FloorPlanMetadata
}

struct FloorPlanCatalogItem: Decodable, Identifiable {
    let stem: String
    let files: [String]
    let metrics: FloorPlanMetrics?
    let scene_name: String?
    var id: String { stem }
}

struct FloorPlanCatalog: Decodable {
    let roomplans: [String]
    let generated: [FloorPlanCatalogItem]
}

struct FloorPlanGenerateResponse: Decodable {
    let stem: String
    let plan: FloorPlanDocument
    let files: [String: String]
    let scene_name: String?
}

enum FloorPlanClient {
    static let origin = "http://127.0.0.1:8765"
    static let api = URL(string: origin + "/api")!

    private static func json<T: Decodable>(_ type: T.Type, _ request: URLRequest) async throws -> T {
        let data = try await RawCapturePreviewClient.request(request, limit: 16 * 1024 * 1024, mimeType: "application/json")
        return try JSONDecoder().decode(type, from: data)
    }

    static func catalog() async throws -> FloorPlanCatalog {
        try await json(FloorPlanCatalog.self, URLRequest(url: api.appending(component: "floorplans")))
    }

    static func captures() async throws -> [StudioCapture] {
        let data = try await RawCapturePreviewClient.request(URLRequest(url: api.appending(component: "scans")),
                                                             limit: 8 * 1024 * 1024, mimeType: "application/json")
        return try CaptureCatalog(data: data).depthCaptures
    }

    static func loadPlan(stem: String) async throws -> FloorPlanDocument {
        let url = api.appending(component: "floorplans").appending(component: stem).appending(component: "plan")
        return try await json(FloorPlanDocument.self, URLRequest(url: url))
    }

    static func generate(
        sourceKind: String,
        sourceName: String,
        outputName: String,
        straighten: Bool,
        orthoSnapDeg: Double,
        straightenObjects: Bool,
        objectSnapDeg: Double,
        objectWallSnapM: Double,
        saveScene: Bool,
        referenceSession: String
    ) async throws -> FloorPlanGenerateResponse {
        struct Body: Encodable {
            let source_kind: String
            let source_name: String
            let output_name: String
            let straighten: Bool
            let ortho_snap_deg: Double
            let detect_objects: Bool
            let straighten_objects: Bool
            let object_snap_deg: Double
            let object_wall_snap_m: Double
            let include_objects_3d: Bool
            let save_scene: Bool
            let reference_session: String
        }
        var req = URLRequest(url: api.appending(component: "floorplans").appending(component: "generate"))
        req.httpMethod = "POST"
        req.setValue(origin, forHTTPHeaderField: "Origin")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONEncoder().encode(Body(
            source_kind: sourceKind,
            source_name: sourceName,
            output_name: outputName,
            straighten: straighten,
            ortho_snap_deg: orthoSnapDeg,
            detect_objects: true,
            straighten_objects: straightenObjects,
            object_snap_deg: objectSnapDeg,
            object_wall_snap_m: objectWallSnapM,
            include_objects_3d: true,
            save_scene: saveScene,
            reference_session: referenceSession
        ))
        return try await json(FloorPlanGenerateResponse.self, req)
    }

    static func straightenObjects(
        stem: String,
        objectSnapDeg: Double,
        objectWallSnapM: Double,
        saveScene: Bool,
        referenceSession: String
    ) async throws -> FloorPlanGenerateResponse {
        struct Body: Encodable {
            let object_snap_deg: Double
            let object_wall_snap_m: Double
            let include_objects_3d: Bool
            let save_scene: Bool
            let reference_session: String
        }
        var req = URLRequest(url: api.appending(component: "floorplans").appending(component: stem).appending(component: "straighten-objects"))
        req.httpMethod = "POST"
        req.setValue(origin, forHTTPHeaderField: "Origin")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONEncoder().encode(Body(
            object_snap_deg: objectSnapDeg,
            object_wall_snap_m: objectWallSnapM,
            include_objects_3d: true,
            save_scene: saveScene,
            reference_session: referenceSession
        ))
        return try await json(FloorPlanGenerateResponse.self, req)
    }

    static func stitch(
        targetPlan: String,
        movingPlan: String,
        outputName: String,
        straighten: Bool,
        orthoSnapDeg: Double,
        saveScene: Bool,
        referenceSession: String
    ) async throws -> FloorPlanGenerateResponse {
        struct Body: Encodable {
            let target_plan: String
            let moving_plan: String
            let output_name: String
            let straighten: Bool
            let ortho_snap_deg: Double
            let save_scene: Bool
            let reference_session: String
        }
        var req = URLRequest(url: api.appending(component: "floorplans").appending(component: "stitch"))
        req.httpMethod = "POST"
        req.setValue(origin, forHTTPHeaderField: "Origin")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONEncoder().encode(Body(
            target_plan: targetPlan,
            moving_plan: movingPlan,
            output_name: outputName,
            straighten: straighten,
            ortho_snap_deg: orthoSnapDeg,
            save_scene: saveScene,
            reference_session: referenceSession
        ))
        return try await json(FloorPlanGenerateResponse.self, req)
    }

    static func downloadOBJ(stem: String) async throws -> URL {
        let (data, response) = try await URLSession.shared.data(for: URLRequest(url: exportURL(stem: stem, kind: "obj")))
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode),
              data.count <= 32 * 1024 * 1024 else {
            throw CapturePreviewError.requestFailed("Could not download 3D wall OBJ for \(stem)")
        }
        let dest = FileManager.default.temporaryDirectory.appendingPathComponent("scanmerge-walls-\(stem).obj")
        try data.write(to: dest, options: .atomic)
        return dest
    }

    static func exportURL(stem: String, kind: String) -> URL {
        api.appending(component: "floorplans").appending(component: stem).appending(component: "file").appending(component: kind)
    }
}
