import Foundation

struct ObjectInput: Decodable, Identifiable {
    let folder, kind, label, state: String
    let count: Int
    var id: String { kind + ":" + folder }
}
struct ObjectCatalog: Decodable {
    let workspace: String
    let worker_configured: Bool
    let minimum: Int
    let inputs: [ObjectInput]
    let warnings: [String]
}
struct ObjectJob: Decodable {
    let id, state, stage: String
    let progress: Double?
    let worker_error, error, model_path: String?
    struct Warning: Decodable { let event: String }
    let last_warning: Warning?
    let files: [String]

    func completedModel(workspace: String) throws -> URL {
        let expected = URL(fileURLWithPath: workspace).appendingPathComponent("results/\(id)/model.usdz")
        guard state == "complete", id.range(of: "^[a-f0-9]{32}$", options: .regularExpression) != nil,
              files.contains("model.usdz"), expected.path == model_path,
              expected.resolvingSymlinksInPath().path == expected.path,
              (try expected.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])).isRegularFile == true,
              (try expected.resourceValues(forKeys: [.fileSizeKey])).fileSize ?? 0 > 0 else {
            throw ObjectIssue("Backend did not publish a readable USDZ in this job’s workspace.")
        }
        return expected
    }
}
struct ObjectIssue: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

