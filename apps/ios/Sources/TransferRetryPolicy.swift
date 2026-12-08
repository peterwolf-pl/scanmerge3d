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
