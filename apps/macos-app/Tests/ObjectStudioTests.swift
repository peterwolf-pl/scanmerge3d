import Foundation

@main
struct ObjectStudioTests {
    static func main() throws {
        let fm = FileManager.default, job = String(repeating: "a", count: 32)
        let root = fm.temporaryDirectory.resolvingSymlinksInPath().appendingPathComponent(UUID().uuidString)
        let folder = root.appendingPathComponent("results/\(job)")
        let model = folder.appendingPathComponent("model.usdz")
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        try Data([1]).write(to: model)
        func status(_ state: String, _ path: String, files: [String] = ["model.usdz"]) throws -> ObjectJob {
            let json: [String: Any] = ["id": job, "stage": "synthetic", "state": state, "model_path": path, "files": files]
            return try JSONDecoder().decode(ObjectJob.self, from: JSONSerialization.data(withJSONObject: json))
        }
        let ok = try status("complete", model.path)
        let url = try ok.completedModel(workspace: root.path)
        precondition(url == model)
        for invalid in [try status("failed", model.path), try status("complete", root.path), try status("complete", model.path, files: [])] {
            precondition((try? invalid.completedModel(workspace: root.path)) == nil)
        }
        precondition((try? ok.completedModel(workspace: root.path + "/sidebar")) == nil)
        let other = root.appendingPathComponent("outside.usdz")
        try fm.moveItem(at: model, to: other)
        try fm.createSymbolicLink(at: model, withDestinationURL: other)
        precondition((try? ok.completedModel(workspace: root.path)) == nil)
        let catalog = try JSONDecoder().decode(ObjectCatalog.self, from: Data(#"{"workspace":"/active","worker_configured":false,"minimum":20,"inputs":[{"folder":"same","kind":"take","label":"press","state":"partial","count":2},{"folder":"same","kind":"legacy","label":"same","state":"photo folder","count":20}],"warnings":[]}"#.utf8))
        precondition(catalog.inputs[0].id != catalog.inputs[1].id && catalog.inputs[0].count < catalog.minimum)
        print("Object Studio protocol checks passed")
    }
}
