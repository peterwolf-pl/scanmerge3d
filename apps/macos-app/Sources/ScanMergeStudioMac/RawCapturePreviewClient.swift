import Foundation

struct StudioCapture: Decodable, Identifiable {
    let name: String
    let label: String?
    let hasDepth: Bool
    var id: String { name }

    enum CodingKeys: String, CodingKey {
        case name, label
        case hasDepth = "has_depth"
    }
}

struct CaptureCatalog {
    struct PackageIssue: Decodable, Identifiable {
        let name: String
        let error: String
        var id: String { name }
    }

    private enum Row: Decodable {
        case capture(StudioCapture), issue(PackageIssue)
        private enum CodingKeys: String, CodingKey { case error }

        init(from decoder: Decoder) throws {
            let keys = try decoder.container(keyedBy: CodingKeys.self)
            if keys.contains(.error) { self = .issue(try PackageIssue(from: decoder)) }
            else { self = .capture(try StudioCapture(from: decoder)) }
        }
    }

    let depthCaptures: [StudioCapture]
    let issues: [PackageIssue]

    init(data: Data) throws {
        guard let rows = try? JSONDecoder().decode([Row].self, from: data) else {
            throw CapturePreviewError.invalidResponse
        }
        var depth: [StudioCapture] = [], errors: [PackageIssue] = [], names = Set<String>()
        for row in rows {
            switch row {
            case .issue(let issue):
                guard names.insert(issue.name).inserted else { throw CapturePreviewError.invalidResponse }
                errors.append(issue)
            case .capture(let capture):
                guard names.insert(capture.name).inserted else { throw CapturePreviewError.invalidResponse }
                if capture.hasDepth { depth.append(capture) }
            }
        }
        depthCaptures = depth
        issues = errors
    }
}

struct ManualCapturePreview {
    let cloud: CapturePointCloud
    let token: String
}

enum CapturePreviewError: LocalizedError {
    case unavailable, invalidCaptureName, invalidResponse, tooLarge, invalidPoints, noDepth
    case requestFailed(String)

    var errorDescription: String? {
        switch self {
        case .unavailable: return "Could not reach local Studio at 127.0.0.1:8765. Check that Studio is running and try again."
        case .invalidCaptureName: return "Studio returned an invalid capture name."
        case .invalidResponse: return "Studio returned an unexpected preview response."
        case .tooLarge: return "Studio's response exceeds the preview size limit."
        case .invalidPoints: return "Studio returned invalid point data."
        case .noDepth: return "No valid LiDAR depth points are available for this capture."
        case .requestFailed(let reason): return reason
        }
    }
}

/// The Studio wire format is packed little-endian Float32 XYZ (meters, ARKit Y-up), then RGB8.
/// Float32 positions are passed through to the renderer; only camera fitting uses the bounds.
struct CapturePointCloud {
    static let recordSize = 15
    static let maxBytes = 100_000 * recordSize
    let positions: [SIMD3<Float>]
    let colors: [SIMD4<Float>]
    let center: SIMD3<Double>
    let radius: Double

    init(data: Data) throws {
        guard data.count <= Self.maxBytes else { throw CapturePreviewError.tooLarge }
        guard data.count.isMultiple(of: Self.recordSize) else { throw CapturePreviewError.invalidPoints }
        guard !data.isEmpty else { throw CapturePreviewError.noDepth }

        let count = data.count / Self.recordSize
        var positions = [SIMD3<Float>]()
        var colors = [SIMD4<Float>]()
        positions.reserveCapacity(count)
        colors.reserveCapacity(count)
        var lo = SIMD3<Double>(repeating: .infinity)
        var hi = SIMD3<Double>(repeating: -.infinity)
        try data.withUnsafeBytes { bytes in
            func readFloat(_ offset: Int) -> Float {
                Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self)))
            }
            for i in 0..<count {
                if i.isMultiple(of: 4096) { try Task.checkCancellation() }
                let offset = i * Self.recordSize
                let p = SIMD3(readFloat(offset), readFloat(offset + 4), readFloat(offset + 8))
                guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { throw CapturePreviewError.invalidPoints }
                positions.append(p)
                colors.append(SIMD4(Float(bytes[offset + 12]) / 255, Float(bytes[offset + 13]) / 255,
                                    Float(bytes[offset + 14]) / 255, 1))
                for axis in 0..<3 {
                    lo[axis] = min(lo[axis], Double(p[axis]))
                    hi[axis] = max(hi[axis], Double(p[axis]))
                }
            }
        }
        let center = (lo + hi) / 2
        let extent = hi - center
        let radius = sqrt(extent.x * extent.x + extent.y * extent.y + extent.z * extent.z)
        // Leave headroom for camera offsets and clip planes when converting to renderer coordinates.
        guard max(abs(center.x), abs(center.y), abs(center.z)) + radius * 100 < Double(Float.greatestFiniteMagnitude)
        else { throw CapturePreviewError.invalidPoints }
        self.positions = positions
        self.colors = colors
        self.center = center
        self.radius = radius
    }
}

struct RawCapturePreviewClient {
    private static let base = URL(string: "http://127.0.0.1:8765/api/scans")!
    private static let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.urlCache = nil
        config.timeoutIntervalForRequest = 15
        config.timeoutIntervalForResource = 30
        return URLSession(configuration: config, delegate: NoRedirect(), delegateQueue: nil)
    }()

    static func previewURL(for name: String) throws -> URL {
        guard name.hasSuffix(".scanmerge"), !name.hasPrefix("."), !name.contains("/"), !name.contains("\\"),
              !name.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains)
        else { throw CapturePreviewError.invalidCaptureName }
        return base.appending(component: name).appending(component: "preview")
    }

    static func captures() async throws -> CaptureCatalog {
        let data = try await request(base, limit: 8 * 1024 * 1024, mimeType: "application/json")
        return try CaptureCatalog(data: data)
    }

    static func manualPreview(for name: String) async throws -> ManualCapturePreview {
        let url = try previewURL(for: name).appending(queryItems: [URLQueryItem(name: "manual", value: "true")])
        let (data, response) = try await receive(URLRequest(url: url), limit: CapturePointCloud.maxBytes,
                                                 mimeType: "application/octet-stream")
        guard let token = response.value(forHTTPHeaderField: "X-ScanMerge-Preview-Token"),
              token.utf8.count == 64, token.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }) else {
            throw CapturePreviewError.requestFailed("Manual start requires an updated Local Studio backend.")
        }
        return try ManualCapturePreview(cloud: CapturePointCloud(data: data), token: token)
    }

    static func pointCloud(for name: String) async throws -> CapturePointCloud {
        let data = try await request(previewURL(for: name), limit: CapturePointCloud.maxBytes,
                                     mimeType: "application/octet-stream")
        return try CapturePointCloud(data: data)
    }

    private static func request(_ url: URL, limit: Int, mimeType: String) async throws -> Data {
        try await request(URLRequest(url: url), limit: limit, mimeType: mimeType)
    }

    // Shared loopback transport for native cloud workflows (no redirects, bounded bodies).
    static func request(_ request: URLRequest, limit: Int, mimeType: String) async throws -> Data {
        try await receive(request, limit: limit, mimeType: mimeType).0
    }

    private static func receive(_ request: URLRequest, limit: Int, mimeType: String) async throws -> (Data, HTTPURLResponse) {
        do {
            try Task.checkCancellation()
            let (bytes, response) = try await session.bytes(for: request)
            defer { bytes.task.cancel() }
            guard let http = response as? HTTPURLResponse else { throw CapturePreviewError.invalidResponse }
            let ok = http.statusCode == 200
            // Use only Studio's documented 400 detail; other non-success bodies need not be read.
            if http.statusCode == 409 { throw CapturePreviewError.requestFailed("Studio is already processing a job. Try again when it finishes.") }
            if !ok, http.statusCode != 400 { throw responseError(status: http.statusCode) }
            if ok, http.mimeType != mimeType { throw CapturePreviewError.invalidResponse }
            let cap = ok ? limit : 8192
            guard http.expectedContentLength <= Int64(cap) else { throw CapturePreviewError.tooLarge }
            var data = Data()
            if http.expectedContentLength > 0 { data.reserveCapacity(Int(http.expectedContentLength)) }
            for try await byte in bytes {
                guard data.count < cap else { throw CapturePreviewError.tooLarge }
                data.append(byte)
            }
            try Task.checkCancellation()
            if !ok { throw responseError(status: http.statusCode, data: data) }
            return (data, http)
        } catch let error as URLError {
            try Task.checkCancellation()
            switch error.code {
            case .cannotConnectToHost, .cannotFindHost, .timedOut, .networkConnectionLost, .notConnectedToInternet:
                throw CapturePreviewError.unavailable
            default:
                throw CapturePreviewError.invalidResponse
            }
        }
    }

    static func responseError(status: Int, data: Data = Data()) -> CapturePreviewError {
        struct Detail: Decodable { let detail: String }
        if status == 400, let detail = try? JSONDecoder().decode(Detail.self, from: data).detail {
            if detail.hasPrefix("No valid depth points") { return .noDepth }
            return .requestFailed(String(detail.prefix(400)))
        }
        return .requestFailed("Local Studio request failed (HTTP \(status)). Refresh the capture list and try again.")
    }

    private final class NoRedirect: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }
}
