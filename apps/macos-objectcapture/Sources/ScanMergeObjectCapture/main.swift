import Foundation
import RealityKit
import Darwin

enum WorkerError: Error, CustomStringConvertible {
    case message(String)
    var description: String {
        switch self { case .message(let text): return text }
    }
}

func event(_ name: String, _ details: [String: Any] = [:]) {
    var payload = details
    payload["event"] = name
    if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
       let line = String(data: data, encoding: .utf8) {
        print(line)
        fflush(stdout)
    }
}

func run() async throws {
    let args = Array(CommandLine.arguments.dropFirst())
    if args == ["--check"] {
        event("capability", ["supported": PhotogrammetrySession.isSupported])
        if !PhotogrammetrySession.isSupported { throw WorkerError.message("Object Capture unavailable") }
        return
    }
    guard args.count == 3 else {
        throw WorkerError.message("Usage: scanmerge-objectcapture INPUT_DIR OUTPUT.usdz preview|medium|full|raw")
    }
    guard PhotogrammetrySession.isSupported else {
        throw WorkerError.message("Object Capture unsupported on this Mac")
    }
    let input = URL(fileURLWithPath: args[0], isDirectory: true).standardizedFileURL
    let output = URL(fileURLWithPath: args[1]).standardizedFileURL
    let fm = FileManager.default
    let detail: PhotogrammetrySession.Request.Detail
    switch args[2] {
    case "preview": detail = .preview
    case "medium": detail = .medium
    case "full": detail = .full
    case "raw": detail = .raw
    default: throw WorkerError.message("Unknown detail level")
    }
    var isDirectory: ObjCBool = false
    guard fm.fileExists(atPath: input.path, isDirectory: &isDirectory), isDirectory.boolValue else {
        throw WorkerError.message("Input must be an existing image directory")
    }
    guard output.pathExtension.lowercased() == "usdz", !fm.fileExists(atPath: output.path) else {
        throw WorkerError.message("Output must be a new USDZ file")
    }
    guard !output.path.hasPrefix(input.path + "/") else {
        throw WorkerError.message("Keep outputs outside the original image directory")
    }
    let extensions: Set<String> = ["jpg", "jpeg", "heic", "heif", "png", "tiff", "tif"]
    let photos = try fm.contentsOfDirectory(at: input, includingPropertiesForKeys: [.isRegularFileKey],
                                          options: [.skipsHiddenFiles]).filter {
        extensions.contains($0.pathExtension.lowercased()) &&
        ((try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true)
    }
    guard photos.count >= 20 else { throw WorkerError.message("At least 20 images required by this worker") }
    let staging = output.deletingLastPathComponent().appendingPathComponent(".capture-" + UUID().uuidString)
    try fm.createDirectory(at: staging, withIntermediateDirectories: false)
    defer { try? fm.removeItem(at: staging) }
    let staged = staging.appendingPathComponent("model.usdz")
    var config = PhotogrammetrySession.Configuration()
    config.featureSensitivity = .high
    config.sampleOrdering = .unordered
    let session = try PhotogrammetrySession(input: input, configuration: config)
    let request = PhotogrammetrySession.Request.modelFile(url: staged, detail: detail, geometry: nil)
    event("started", ["images": photos.count, "detail": args[2]])
    try session.process(requests: [request])
    var modelComplete = false
    var processingComplete = false
    var warnings = 0
    for try await update in session.outputs {
        switch update {
        case .requestProgress(_, let fraction):
            event("progress", ["fraction": fraction])
        case .invalidSample(let id, let reason):
            warnings += 1
            event("invalidSample", ["id": id, "reason": reason])
        case .skippedSample(let id):
            warnings += 1
            event("skippedSample", ["id": id])
        case .automaticDownsampling:
            warnings += 1
            event("automaticDownsampling")
        case .requestError(_, let error):
            throw error
        case .requestComplete(let completed, let result):
            if completed == request, case .modelFile(_) = result {
                modelComplete = true
                event("modelComplete")
            }
        case .processingCancelled:
            throw WorkerError.message("Reconstruction cancelled")
        case .processingComplete:
            processingComplete = true
        default:
            break
        }
        if processingComplete { break }
    }
    guard modelComplete, processingComplete,
          let size = try? staged.resourceValues(forKeys: [.fileSizeKey]).fileSize,
          size > 0 else {
        throw WorkerError.message("Reconstruction did not produce a complete model")
    }
    // Same-directory publication; do not overwrite existing output.
    try fm.moveItem(at: staged, to: output)
    event("finished", ["output": output.path, "bytes": size, "warnings": warnings,
                       "requiresGeometricValidation": true])
}

do {
    try await run()
} catch {
    event("error", ["message": String(describing: error)])
    exit(1)
}
