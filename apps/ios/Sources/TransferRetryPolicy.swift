import Foundation

/// Pure-Foundation Phase 10 retry policy, exponential backoff, and incomplete package validator.
public struct TransferRetryPolicy {
    public static let defaultMaxRetries = 4

    public static func delaySeconds(attempt: Int, baseDelay: Double = 1.5, maxDelay: Double = 30.0) -> Double {
        let clampedAttempt = max(0, min(attempt, 10))
        let expDelay = baseDelay * pow(2.0, Double(clampedAttempt))
        return min(maxDelay, expDelay)
    }

    public static func shouldRetry(statusCode: Int) -> Bool {
        // Never retry authentication/TLS/forbidden/integrity rejection status codes automatically
        if statusCode == 401 || statusCode == 403 || statusCode == 409 || statusCode == 422 {
            return false
        }
        return statusCode == 408 || statusCode == 429 || (500...599).contains(statusCode)
    }

    public static func shouldRetry(error: Error) -> Bool {
        let ns = error as NSError
        if ns.domain == NSURLErrorDomain {
            switch ns.code {
            case NSURLErrorTimedOut,
                 NSURLErrorCannotFindHost,
                 NSURLErrorCannotConnectToHost,
                 NSURLErrorNetworkConnectionLost,
                 NSURLErrorNotConnectedToInternet,
                 NSURLErrorDNSLookupFailed:
                return true
            case NSURLErrorServerCertificateUntrusted,
                 NSURLErrorServerCertificateHasBadDate,
                 NSURLErrorServerCertificateHasUnknownRoot,
                 NSURLErrorServerCertificateNotYetValid,
                 NSURLErrorClientCertificateRejected,
                 NSURLErrorSecureConnectionFailed,
                 NSURLErrorCancelled:
                // Never bypass or blindly spin on TLS validation failures or cancellation
                return false
            default:
                return false
            }
        }
        return false
    }
}

public enum CapturePackageHealth: Equatable {
    case valid(sessionID: String, frameCount: Int)
    case incomplete(reason: String)
    case duplicate(sessionID: String)
}

public enum CapturePackageValidator {
    private struct MinimalManifest: Decodable {
        let session_id: String?
        let state: String?
        let frame_count: Int?
    }

    public static func inspect(packageURL: URL, knownSessionIDs: Set<String> = []) -> CapturePackageHealth {
        let manifestURL = packageURL.appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: manifestURL),
              let manifest = try? JSONDecoder().decode(MinimalManifest.self, from: data) else {
            return .incomplete(reason: "Missing or unreadable manifest.json")
        }
        guard let rawID = manifest.session_id?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              UUID(uuidString: rawID) != nil else {
            return .incomplete(reason: "Missing valid session_id UUID")
        }
        guard manifest.state == "complete" else {
            return .incomplete(reason: "Capture state is '\(manifest.state ?? "unknown")' (not complete)")
        }
        let frames = manifest.frame_count ?? 0
        guard frames > 0 else {
            return .incomplete(reason: "Zero committed frames recorded")
        }
        if knownSessionIDs.contains(rawID) {
            return .duplicate(sessionID: rawID)
        }
        return .valid(sessionID: rawID, frameCount: frames)
    }
}

public struct RoomPlanMetaRecord: Codable, Equatable {
    public let session_id: String
    public let label: String
    public let walls: Int?
    public let rooms: Int?
}

public enum LocalCapturePackageKind: String, Equatable {
    case pointCloud = "LiDAR"
    case roomPlan = "Walls"
    case objectSet = "Object"
}

public enum RoomPlanPackageValidator {
    private struct MinimalRoomPlan: Decodable {
        struct Wall: Decodable {}
        let walls: [Wall]?
    }

    public static func metaURL(for roomPlanURL: URL) -> URL {
        let base = roomPlanURL.deletingPathExtension().deletingPathExtension()
        return base.appendingPathExtension("roomplan").appendingPathExtension("meta.json")
    }

    public static func inspect(fileURL: URL, knownSessionIDs: Set<String> = []) -> CapturePackageHealth {
        guard fileURL.lastPathComponent.hasSuffix(".roomplan.json"),
              let data = try? Data(contentsOf: fileURL),
              !data.isEmpty else {
            return .incomplete(reason: "Missing or empty .roomplan.json")
        }
        let wallCount: Int
        if let raw = try? JSONDecoder().decode(MinimalRoomPlan.self, from: data), let walls = raw.walls {
            wallCount = walls.count
        } else {
            wallCount = 0
        }
        guard wallCount > 0 else {
            return .incomplete(reason: "RoomPlan contains no walls")
        }
        let sid: String
        let mURL = metaURL(for: fileURL)
        if let metaData = try? Data(contentsOf: mURL),
           let meta = try? JSONDecoder().decode(RoomPlanMetaRecord.self, from: metaData),
           UUID(uuidString: meta.session_id) != nil {
            sid = meta.session_id.lowercased()
        } else {
            // Deterministic fallback UUIDv4-formatted key from filename so legacy files stay trackable.
            let stem = fileURL.deletingPathExtension().deletingPathExtension().lastPathComponent.lowercased()
            let suffix = stem.split(separator: "-").last.map(String.init) ?? stem
            sid = "roomplan-" + suffix
        }
        if knownSessionIDs.contains(sid) {
            return .duplicate(sessionID: sid)
        }
        return .valid(sessionID: sid, frameCount: wallCount)
    }
}

public enum ObjectSetPackageValidator {
    private struct MinimalTake: Decodable {
        let session_id: String?
        let object_label: String?
        let state: String?
        let photo_count: Int?
    }

    public static func inspect(packageURL: URL, knownSessionIDs: Set<String> = []) -> CapturePackageHealth {
        let takeURL = packageURL.appendingPathComponent("take.json")
        guard let data = try? Data(contentsOf: takeURL),
              let take = try? JSONDecoder().decode(MinimalTake.self, from: data) else {
            return .incomplete(reason: "Missing or unreadable take.json")
        }
        guard let rawID = take.session_id?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              UUID(uuidString: rawID) != nil else {
            return .incomplete(reason: "Missing valid take session_id UUID")
        }
        let state = take.state ?? "unknown"
        guard state == "finished" || state == "partial" else {
            return .incomplete(reason: "Object take state is '\(state)' (not finalized)")
        }
        let photos = take.photo_count ?? 0
        guard photos > 0 else {
            return .incomplete(reason: "Zero committed photos recorded")
        }
        let photosDir = packageURL.appendingPathComponent("photos").appendingPathComponent(rawID)
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: photosDir.path, isDirectory: &isDir), isDir.boolValue else {
            return .incomplete(reason: "Missing photos directory for object take")
        }
        if knownSessionIDs.contains(rawID) {
            return .duplicate(sessionID: rawID)
        }
        return .valid(sessionID: rawID, frameCount: photos)
    }
}
