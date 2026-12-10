import SwiftUI
import Foundation
import CryptoKit
import Security

private struct OfferedFile: Codable {
    let path: String
    let size: Int
    let sha256: String
}
private struct TransferOffer: Codable {
    let session_id: String
    let files: [OfferedFile]
}
private struct OfferReply: Decodable {
    let session_id: String
    let published: Bool
    let missing: [String]
    let partial: [String: Int]?
}
private struct PublishReply: Decodable {
    let session_id: String
    let published: Bool
}
private struct FileReply: Decodable { let verified: Bool }
private struct TransferManifest: Decodable {
    let session_id: String
    let label: String?
    let state: String
}
private struct TransferTakeManifest: Decodable {
    let session_id: String
    let object_label: String
    let state: String
    let photo_count: Int
}
private enum TransferError: LocalizedError {
    case message(String)
    case httpStatus(Int, String)
    var errorDescription: String? {
        switch self {
        case .message(let text): return text
        case .httpStatus(_, let text): return text
        }
    }
}

private enum CaptureTransfer {
    private static func buildEntries(root: URL) throws -> [OfferedFile] {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(at: root,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey],
            options: [.skipsHiddenFiles]) else {
            throw TransferError.message("Cannot enumerate capture")
        }
        var entries: [OfferedFile] = []
        for case let file as URL in enumerator {
            try Task.checkCancellation()
            let info = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
            if info.isSymbolicLink == true { throw TransferError.message("Symbolic link in capture") }
            guard info.isRegularFile == true, let size = info.fileSize else { continue }
            let relative = String(file.path.dropFirst(root.path.count + 1))
            guard size > 0 && size <= 32 * 1024 * 1024 else {
                throw TransferError.message("Unsupported file size: " + relative)
            }
            let handle = try FileHandle(forReadingFrom: file)
            defer { try? handle.close() }
            var hash = SHA256()
            while let chunk = try handle.read(upToCount: 1024 * 1024), !chunk.isEmpty {
                try Task.checkCancellation()
                hash.update(data: chunk)
            }
            let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
            entries.append(OfferedFile(path: relative, size: size, sha256: digest))
        }
        return entries.sorted { $0.path < $1.path }
    }

    static func offer(for root: URL) throws -> TransferOffer {
        let manifest = try JSONDecoder().decode(TransferManifest.self,
            from: Data(contentsOf: root.appendingPathComponent("manifest.json")))
        guard manifest.state == "complete", let id = UUID(uuidString: manifest.session_id) else {
            throw TransferError.message("Select a finished capture")
        }
        return TransferOffer(session_id: id.uuidString.lowercased(), files: try buildEntries(root: root))
    }

    static func objectTakeOffer(for root: URL) throws -> TransferOffer {
        let take = try JSONDecoder().decode(TransferTakeManifest.self,
            from: Data(contentsOf: root.appendingPathComponent("take.json")))
        guard (take.state == "finished" || take.state == "partial"),
              take.photo_count > 0,
              let id = UUID(uuidString: take.session_id) else {
            throw TransferError.message("Select a finalized object take")
        }
        return TransferOffer(session_id: id.uuidString.lowercased(), files: try buildEntries(root: root))
    }

    static func send(root: URL, endpoint: String, token: String, pinnedCADER: Data? = nil,
                     progress: @escaping @Sendable (String, Double) async -> Void) async throws {
        let offer = try await Task.detached(priority: .utility) { try Self.offer(for: root) }.value
        try await sendPackage(root: root, offer: offer, offerRoute: "v1/offer",
                              fileRoutePrefix: "v1/session/\(offer.session_id)/file/",
                              publishRoute: "v1/session/\(offer.session_id)/publish",
                              endpoint: endpoint, token: token, pinnedCADER: pinnedCADER, progress: progress)
    }

    static func sendObjectTake(root: URL, endpoint: String, token: String, pinnedCADER: Data? = nil,
                               progress: @escaping @Sendable (String, Double) async -> Void) async throws {
        let offer = try await Task.detached(priority: .utility) { try Self.objectTakeOffer(for: root) }.value
        try await sendPackage(root: root, offer: offer, offerRoute: "v1/object-take/offer",
                              fileRoutePrefix: "v1/object-take/\(offer.session_id)/file/",
                              publishRoute: "v1/object-take/\(offer.session_id)/publish",
                              endpoint: endpoint, token: token, pinnedCADER: pinnedCADER, progress: progress)
    }

    private static func sendPackage(root: URL, offer: TransferOffer, offerRoute: String,
                                    fileRoutePrefix: String, publishRoute: String,
                                    endpoint: String, token: String, pinnedCADER: Data? = nil,
                                    progress: @escaping @Sendable (String, Double) async -> Void) async throws {
        guard let parts = URLComponents(string: endpoint),
              parts.scheme == "https", let host = parts.host,
              parts.user == nil, parts.password == nil, parts.query == nil,
              parts.fragment == nil, ["", "/"].contains(parts.path),
              let base = parts.url, token.count >= 32 else {
            throw TransferError.message("Enter HTTPS receiver address and pairing token")
        }
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 90
        config.timeoutIntervalForResource = 600
        config.waitsForConnectivity = true
        config.allowsExpensiveNetworkAccess = true
        config.httpShouldSetCookies = false
        let delegate = ReceiverSessionDelegate(expectedHost: host, pinnedCADER: pinnedCADER)
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        func request(_ path: String, method: String) -> URLRequest {
            let url = path.split(separator: "/").reduce(base) { $0.appendingPathComponent(String($1)) }
            var r = URLRequest(url: url)
            r.httpMethod = method
            r.setValue("Bearer " + token, forHTTPHeaderField: "Authorization")
            return r
        }
        func check(_ response: URLResponse) throws {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard (200..<300).contains(code) else {
                throw TransferError.httpStatus(code, "Receiver HTTP \(code)")
            }
        }
        await progress("Preparing transfer manifest", 0)
        var offerRequest = request(offerRoute, method: "POST")
        offerRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
        offerRequest.httpBody = try JSONEncoder().encode(offer)
        let (responseData, response) = try await session.data(for: offerRequest)
        try check(response)
        let reply = try JSONDecoder().decode(OfferReply.self, from: responseData)
        guard reply.session_id == offer.session_id else { throw TransferError.message("Session mismatch") }
        if reply.published { await progress("Already verified on Mac", 1); return }
        let files = Dictionary(uniqueKeysWithValues: offer.files.map { ($0.path, $0) })
        let missing = Set(reply.missing)
        guard missing.count == reply.missing.count, missing.isSubset(of: Set(files.keys)) else {
            throw TransferError.message("Invalid receiver file list")
        }
        let partialOffsets = reply.partial ?? [:]
        let total = offer.files.reduce(0) { $0 + Int64($1.size) }
        var sent = offer.files.filter { !missing.contains($0.path) }.reduce(0) { $0 + Int64($1.size) }
        for name in reply.missing {
            try Task.checkCancellation()
            guard let file = files[name] else { throw TransferError.message("Unknown file") }
            let offset = max(0, min(partialOffsets[name] ?? 0, file.size))
            await progress("Sending " + name + (offset > 0 ? " (resume @ \(offset) B)" : ""), Double(sent)/Double(max(total,1)))
            var r = request(fileRoutePrefix + name, method: "PUT")
            r.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
            let fileURL = root.appendingPathComponent(name)
            let (data, response): (Data, URLResponse)
            if offset > 0, let fh = try? FileHandle(forReadingFrom: fileURL) {
                defer { try? fh.close() }
                try fh.seek(toOffset: UInt64(offset))
                let rem = fh.readDataToEndOfFile()
                r.setValue(String(offset), forHTTPHeaderField: "X-ScanMerge-Offset")
                (data, response) = try await session.upload(for: r, from: rem)
            } else {
                (data, response) = try await session.upload(for: r, fromFile: fileURL)
            }
            try check(response)
            guard try JSONDecoder().decode(FileReply.self, from: data).verified else {
                throw TransferError.message("File not verified")
            }
            sent += Int64(file.size)
        }
        await progress("Mac verifying and publishing", 0.99)
        let (data, published) = try await session.data(for: request(publishRoute, method: "POST"))
        try check(published)
        let result = try JSONDecoder().decode(PublishReply.self, from: data)
        guard result.published, result.session_id == offer.session_id else {
            throw TransferError.message("Publication not confirmed")
        }
        await progress("Verified on Mac; original retained on iPhone", 1)
    }
}

/// Refuse token redirects and evaluate TLS against either system trust or the QR-pinned Local CA.
private final class ReceiverSessionDelegate: NSObject, URLSessionTaskDelegate {
    private let expectedHost: String
    private let pinnedCADER: Data?

    init(expectedHost: String, pinnedCADER: Data?) {
        self.expectedHost = expectedHost
        self.pinnedCADER = pinnedCADER
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    func urlSession(_ session: URLSession,
                    didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              let serverTrust = challenge.protectionSpace.serverTrust else {
            completionHandler(.performDefaultHandling, nil)
            return
        }
        if SecTrustEvaluateWithError(serverTrust, nil) {
            completionHandler(.useCredential, URLCredential(trust: serverTrust))
            return
        }
        guard challenge.protectionSpace.host.caseInsensitiveCompare(expectedHost) == .orderedSame,
              let pinnedCADER,
              let anchor = SecCertificateCreateWithData(nil, pinnedCADER as CFData),
              let chain = SecTrustCopyCertificateChain(serverTrust) as? [SecCertificate],
              !chain.isEmpty else {
            completionHandler(.cancelAuthenticationChallenge, nil)
            return
        }
        var customTrust: SecTrust?
        let policy = SecPolicyCreateSSL(true, challenge.protectionSpace.host as CFString)
        guard SecTrustCreateWithCertificates(chain as CFArray, policy, &customTrust) == errSecSuccess,
              let evaluated = customTrust else {
            completionHandler(.cancelAuthenticationChallenge, nil)
            return
        }
        SecTrustSetAnchorCertificates(evaluated, [anchor] as CFArray)
        SecTrustSetAnchorCertificatesOnly(evaluated, true)
        if SecTrustEvaluateWithError(evaluated, nil) {
            completionHandler(.useCredential, URLCredential(trust: evaluated))
        } else {
            completionHandler(.cancelAuthenticationChallenge, nil)
        }
    }
}

struct DiscoveredMac: Identifiable, Hashable {
    let id: String
    let name: String
    let endpoint: String
}

private enum KeychainTokenStore {
    private static let service = "pl.scanmerge3d.capture.transfer"
    private static let tokenAccount = "pairing-token"
    private static let caAccount = "pinned-ca-der"

    private static func loadData(account: String) -> Data? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var result: AnyObject?
        guard SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess else {
            return nil
        }
        return result as? Data
    }

    private static func saveData(_ data: Data?, account: String) {
        let baseQuery: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        guard let data, !data.isEmpty else {
            SecItemDelete(baseQuery as CFDictionary)
            return
        }
        let status = SecItemUpdate(baseQuery as CFDictionary, [kSecValueData as String: data] as CFDictionary)
        if status == errSecItemNotFound {
            var addQuery = baseQuery
            addQuery[kSecValueData as String] = data
            addQuery[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
            SecItemAdd(addQuery as CFDictionary, nil)
        }
    }

    static func loadToken() -> String {
        guard let data = loadData(account: tokenAccount),
              let value = String(data: data, encoding: .utf8) else { return "" }
        return value
    }

    static func saveToken(_ token: String) {
        let clean = token.trimmingCharacters(in: .whitespacesAndNewlines)
        saveData(clean.isEmpty ? nil : Data(clean.utf8), account: tokenAccount)
    }

    static func loadCACert() -> Data? { loadData(account: caAccount) }
    static func saveCACert(_ der: Data?) { saveData(der, account: caAccount) }
}

private final class BonjourMacDiscovery: NSObject, NetServiceBrowserDelegate, NetServiceDelegate {
    private let browser = NetServiceBrowser()
    private var resolving: [NetService] = []
    private var resolved: [String: DiscoveredMac] = [:]
    var onChange: (([DiscoveredMac]) -> Void)?

    func start() {
        stop()
        browser.delegate = self
        browser.searchForServices(ofType: "_scanmerge._tcp.", inDomain: "local.")
    }

    func stop() {
        browser.stop()
        browser.delegate = nil
        resolving.forEach { $0.stop(); $0.delegate = nil }
        resolving.removeAll()
        resolved.removeAll()
    }

    func netServiceBrowser(_ browser: NetServiceBrowser, didFind service: NetService, moreComing: Bool) {
        resolving.append(service)
        service.delegate = self
        service.resolve(withTimeout: 5.0)
    }

    func netServiceBrowser(_ browser: NetServiceBrowser, didRemove service: NetService, moreComing: Bool) {
        resolved.removeValue(forKey: service.name)
        resolving.removeAll { $0 == service }
        onChange?(resolved.values.sorted { $0.name < $1.name })
    }

    func netServiceDidResolveAddress(_ sender: NetService) {
        guard let rawHost = sender.hostName, sender.port > 0 else { return }
        let host = rawHost.hasSuffix(".") ? String(rawHost.dropLast()) : rawHost
        let endpoint = "https://\(host):\(sender.port)"
        resolved[sender.name] = DiscoveredMac(id: sender.name, name: sender.name, endpoint: endpoint)
        onChange?(resolved.values.sorted { $0.name < $1.name })
    }
}

@MainActor
final class AutoTransferManager: ObservableObject {
    private enum Keys {
        static let endpoint = "scanmerge.transfer.endpoint"
        static let autoUpload = "scanmerge.transfer.autoUpload"
        static let uploaded = "scanmerge.transfer.uploadedSessionIDs"
    }

    @Published var endpoint: String {
        didSet { UserDefaults.standard.set(endpoint.trimmingCharacters(in: .whitespacesAndNewlines), forKey: Keys.endpoint) }
    }
    @Published var token: String {
        didSet { KeychainTokenStore.saveToken(token) }
    }
    @Published private(set) var pinnedCACertDER: Data? {
        didSet { KeychainTokenStore.saveCACert(pinnedCACertDER) }
    }
    @Published var autoUploadEnabled: Bool {
        didSet { UserDefaults.standard.set(autoUploadEnabled, forKey: Keys.autoUpload) }
    }
    @Published private(set) var discoveredMacs: [DiscoveredMac] = []
    @Published private(set) var folders: [URL] = []
    @Published private(set) var incompleteFolders: [(url: URL, reason: String)] = []
    @Published private(set) var uploadedSessionIDs: Set<String>
    @Published var selected: URL?
    @Published private(set) var isSyncing = false
    @Published private(set) var status = "Not paired"
    @Published private(set) var fraction = 0.0
    @Published private(set) var lastError: String?

    private let discovery = BonjourMacDiscovery()
    private var syncTask: Task<Void, Never>?

    var isConfigured: Bool {
        guard let parts = URLComponents(string: endpoint.trimmingCharacters(in: .whitespacesAndNewlines)),
              parts.scheme == "https", parts.host != nil else { return false }
        return token.trimmingCharacters(in: .whitespacesAndNewlines).count >= 32
    }

    var pendingFolders: [URL] {
        folders.filter { !isUploaded($0) }
    }

    init() {
        let savedEndpoint = UserDefaults.standard.string(forKey: Keys.endpoint) ?? ""
        let savedToken = KeychainTokenStore.loadToken()
        let savedCA = KeychainTokenStore.loadCACert()
        let savedAuto = UserDefaults.standard.object(forKey: Keys.autoUpload) as? Bool ?? true
        let savedUploaded = Set(UserDefaults.standard.stringArray(forKey: Keys.uploaded) ?? [])
        self.endpoint = savedEndpoint
        self.token = savedToken
        self.pinnedCACertDER = savedCA
        self.autoUploadEnabled = savedAuto
        self.uploadedSessionIDs = savedUploaded
        self.discovery.onChange = { [weak self] macs in
            Task { @MainActor [weak self] in
                self?.handleDiscoveredMacs(macs)
            }
        }
        refreshFolders()
        if isConfigured {
            status = pendingFolders.isEmpty ? "Mac auto-sync ready" : "\(pendingFolders.count) scan(s) waiting for Mac"
        }
    }

    func startDiscovery() {
        discovery.start()
    }

    func stopDiscovery() {
        discovery.stop()
    }

    private func handleDiscoveredMacs(_ macs: [DiscoveredMac]) {
        discoveredMacs = macs
        if endpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, let first = macs.first {
            endpoint = first.endpoint
        }
        if !macs.isEmpty {
            syncPendingIfReady()
        }
    }

    func isUploaded(_ folder: URL) -> Bool {
        let id = sessionIdentifier(for: folder).lowercased()
        return uploadedSessionIDs.contains(id)
    }

    private func kindForFolder(_ url: URL) -> LocalCapturePackageKind {
        if url.pathExtension == "scanmerge" { return .pointCloud }
        if url.lastPathComponent.hasSuffix(".roomplan.json") { return .roomPlan }
        return .objectSet
    }

    private func sessionIdentifier(for folder: URL) -> String {
        switch kindForFolder(folder) {
        case .pointCloud:
            if let data = try? Data(contentsOf: folder.appendingPathComponent("manifest.json")),
               let m = try? JSONDecoder().decode(TransferManifest.self, from: data) {
                return m.session_id.lowercased()
            }
            return folder.deletingPathExtension().lastPathComponent.lowercased()
        case .roomPlan:
            let metaURL = RoomPlanPackageValidator.metaURL(for: folder)
            if let data = try? Data(contentsOf: metaURL),
               let m = try? JSONDecoder().decode(RoomPlanMetaRecord.self, from: data),
               UUID(uuidString: m.session_id) != nil {
                return m.session_id.lowercased()
            }
            // Promote standalone .roomplan.json with a persisted UUID sidecar so Mac transfer stays idempotent.
            let freshID = UUID().uuidString.lowercased()
            let baseLabel = folder.deletingPathExtension().deletingPathExtension().lastPathComponent
            let meta = RoomPlanMetaRecord(session_id: freshID, label: baseLabel, walls: nil, rooms: nil)
            if let encoded = try? JSONEncoder().encode(meta) {
                try? encoded.write(to: metaURL, options: .atomic)
            }
            return freshID
        case .objectSet:
            if let data = try? Data(contentsOf: folder.appendingPathComponent("take.json")),
               let t = try? JSONDecoder().decode(TransferTakeManifest.self, from: data) {
                return t.session_id.lowercased()
            }
            return folder.lastPathComponent.lowercased()
        }
    }

    func labelForFolder(_ folder: URL) -> String {
        switch kindForFolder(folder) {
        case .pointCloud:
            if let data = try? Data(contentsOf: folder.appendingPathComponent("manifest.json")),
               let m = try? JSONDecoder().decode(TransferManifest.self, from: data),
               let label = m.label, !label.isEmpty {
                return "[LiDAR] \(label) (\(folder.deletingPathExtension().lastPathComponent.prefix(8)))"
            }
            return "[LiDAR] \(folder.deletingPathExtension().lastPathComponent)"
        case .roomPlan:
            let metaURL = RoomPlanPackageValidator.metaURL(for: folder)
            if let data = try? Data(contentsOf: metaURL),
               let m = try? JSONDecoder().decode(RoomPlanMetaRecord.self, from: data),
               !m.label.isEmpty {
                let wText = m.walls.map { " · \($0)w" } ?? ""
                return "[Walls] \(m.label)\(wText)"
            }
            return "[Walls] \(folder.deletingPathExtension().deletingPathExtension().lastPathComponent)"
        case .objectSet:
            if let data = try? Data(contentsOf: folder.appendingPathComponent("take.json")),
               let t = try? JSONDecoder().decode(TransferTakeManifest.self, from: data) {
                return "[Object] \(t.object_label) (\(t.photo_count)p)"
            }
            return "[Object] \(folder.lastPathComponent.prefix(8))"
        }
    }

    private func markUploaded(_ sessionID: String) {
        uploadedSessionIDs.insert(sessionID.lowercased())
        UserDefaults.standard.set(Array(uploadedSessionIDs).sorted(), forKey: Keys.uploaded)
    }

    func clearUploadedHistory() {
        uploadedSessionIDs.removeAll()
        UserDefaults.standard.removeObject(forKey: Keys.uploaded)
        lastError = nil
        refreshFolders()
    }

    @discardableResult
    func handlePairingURL(_ url: URL) -> Bool {
        guard url.scheme?.lowercased() == "scanmerge3d",
              url.host?.lowercased() == "pair",
              let comps = URLComponents(url: url, resolvingAgainstBaseURL: false),
              let items = comps.queryItems else {
            return false
        }
        let pairedURL = items.first(where: { $0.name == "url" })?.value?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let pairedToken = items.first(where: { $0.name == "token" })?.value?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !pairedURL.isEmpty, pairedToken.count >= 32 else {
            lastError = "Invalid pairing link"
            return false
        }
        if let caParam = items.first(where: { $0.name == "ca" })?.value, !caParam.isEmpty {
            var b64 = caParam.replacingOccurrences(of: "-", with: "+").replacingOccurrences(of: "_", with: "/")
            let rem = b64.count % 4
            if rem > 0 { b64 += String(repeating: "=", count: 4 - rem) }
            if let der = Data(base64Encoded: b64), SecCertificateCreateWithData(nil, der as CFData) != nil {
                pinnedCACertDER = der
            }
        }
        endpoint = pairedURL
        token = pairedToken
        autoUploadEnabled = true
        lastError = nil
        status = pinnedCACertDER != nil ? "Paired with Mac CA ✓" : "Paired with Mac receiver"
        syncPendingIfReady()
        return true
    }

    func refreshFolders() {
        do {
            let fm = FileManager.default
            let docs = try fm.url(for: .documentDirectory, in: .userDomainMask,
                                  appropriateFor: nil, create: false)
            var completeList: [URL] = []
            var incompleteList: [(url: URL, reason: String)] = []

            let allScanDirs = (try? fm.contentsOfDirectory(at: docs, includingPropertiesForKeys: [.isDirectoryKey]))?
                .filter { $0.pathExtension == "scanmerge" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent } ?? []
            for p in allScanDirs {
                switch CapturePackageValidator.inspect(packageURL: p) {
                case .valid, .duplicate:
                    completeList.append(p)
                case .incomplete(let reason):
                    incompleteList.append((p, reason))
                }
            }

            let roomPlansDir = docs.appendingPathComponent("RoomPlans", isDirectory: true)
            let allRoomPlans = (try? fm.contentsOfDirectory(at: roomPlansDir, includingPropertiesForKeys: [.isRegularFileKey]))?
                .filter { $0.lastPathComponent.hasSuffix(".roomplan.json") }
                .sorted { $0.lastPathComponent < $1.lastPathComponent } ?? []
            for p in allRoomPlans {
                switch RoomPlanPackageValidator.inspect(fileURL: p) {
                case .valid, .duplicate:
                    completeList.append(p)
                case .incomplete(let reason):
                    incompleteList.append((p, reason))
                }
            }

            let objectSetsDir = docs.appendingPathComponent("ObjectSets", isDirectory: true)
            let allObjects = (try? fm.contentsOfDirectory(at: objectSetsDir, includingPropertiesForKeys: [.isDirectoryKey]))?
                .filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true && !$0.lastPathComponent.hasPrefix(".") }
                .sorted { $0.lastPathComponent < $1.lastPathComponent } ?? []
            for p in allObjects {
                switch ObjectSetPackageValidator.inspect(packageURL: p) {
                case .valid, .duplicate:
                    completeList.append(p)
                case .incomplete(let reason):
                    incompleteList.append((p, reason))
                }
            }

            folders = completeList
            incompleteFolders = incompleteList
            if let current = selected, !folders.contains(current) { selected = nil }
            if selected == nil { selected = pendingFolders.first ?? folders.first }
        } catch {
            lastError = error.localizedDescription
        }
    }

    func enqueueCompletedSession(at root: URL) {
        refreshFolders()
        lastError = nil
        selected = root
        guard autoUploadEnabled, isConfigured else {
            status = isConfigured ? "Saved locally (auto-upload off)" : "Saved locally; pair Mac to auto-send"
            return
        }
        syncPendingSessions(priorityRoot: root)
    }

    func syncPendingIfReady() {
        refreshFolders()
        guard autoUploadEnabled, isConfigured, !isSyncing, !pendingFolders.isEmpty else { return }
        syncPendingSessions()
    }

    func syncSelectedNow() {
        guard let root = selected else { return }
        syncPendingSessions(forceRoots: [root])
    }

    func syncPendingSessions(priorityRoot: URL? = nil, forceRoots: [URL]? = nil) {
        refreshFolders()
        guard syncTask == nil else { return }
        let address = endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let secret = token.trimmingCharacters(in: .whitespacesAndNewlines)
        var queue = forceRoots ?? pendingFolders
        if let priorityRoot, forceRoots == nil, let idx = queue.firstIndex(of: priorityRoot) {
            queue.remove(at: idx)
            queue.insert(priorityRoot, at: 0)
        }
        guard !queue.isEmpty else {
            status = "All scans synced to Mac"
            fraction = 1.0
            return
        }
        isSyncing = true
        lastError = nil
        fraction = 0
        syncTask = Task {
            let bgTaskID = UIApplication.shared.beginBackgroundTask(withName: "ScanMerge3DTransfer") {
                self.syncTask?.cancel()
            }
            defer {
                UIApplication.shared.endBackgroundTask(bgTaskID)
                self.isSyncing = false
                self.syncTask = nil
            }
            for (index, root) in queue.enumerated() {
                if Task.isCancelled { break }
                let shortName = self.labelForFolder(root)
                let sessionID = self.sessionIdentifier(for: root)
                let kind = self.kindForFolder(root)
                var attempt = 0
                var succeeded = false
                while !Task.isCancelled && !succeeded {
                    do {
                        switch kind {
                        case .pointCloud:
                            try await CaptureTransfer.send(root: root, endpoint: address, token: secret,
                                                           pinnedCADER: self.pinnedCACertDER) { text, value in
                                await MainActor.run {
                                    self.status = "[\(index + 1)/\(queue.count)] \(shortName): \(text)"
                                    self.fraction = value
                                }
                            }
                        case .objectSet:
                            try await CaptureTransfer.sendObjectTake(root: root, endpoint: address, token: secret,
                                                                     pinnedCADER: self.pinnedCACertDER) { text, value in
                                await MainActor.run {
                                    self.status = "[\(index + 1)/\(queue.count)] \(shortName): \(text)"
                                    self.fraction = value
                                }
                            }
                        case .roomPlan:
                            self.status = "[\(index + 1)/\(queue.count)] \(shortName): sending floor plan..."
                            self.fraction = 0.25
                            let jsonData = try Data(contentsOf: root)
                            let uuid = UUID(uuidString: sessionID) ?? UUID()
                            let meta = (try? Data(contentsOf: RoomPlanPackageValidator.metaURL(for: root)))
                                .flatMap { try? JSONDecoder().decode(RoomPlanMetaRecord.self, from: $0) }
                            let planLabel = meta?.label ?? root.deletingPathExtension().deletingPathExtension().lastPathComponent
                            _ = try await self.sendRoomPlan(sessionID: uuid, label: planLabel, jsonData: jsonData)
                            self.fraction = 1.0
                        }
                        self.markUploaded(sessionID)
                        self.status = "Verified on Mac ✓ (\(shortName))"
                        succeeded = true
                    } catch {
                        if Task.isCancelled {
                            self.status = "Cancelled; resume later"
                            break
                        }
                        let retryable: Bool
                        if case TransferError.httpStatus(let code, _) = error {
                            retryable = TransferRetryPolicy.shouldRetry(statusCode: code)
                        } else {
                            retryable = TransferRetryPolicy.shouldRetry(error: error)
                        }
                        if attempt < TransferRetryPolicy.defaultMaxRetries && retryable {
                            let delay = TransferRetryPolicy.delaySeconds(attempt: attempt)
                            attempt += 1
                            self.status = "[\(index + 1)/\(queue.count)] \(shortName): retrying in \(Int(delay))s (attempt \(attempt))..."
                            try? await Task.sleep(for: .seconds(delay))
                            continue
                        }
                        let desc = error.localizedDescription
                        self.lastError = desc
                        self.status = "Saved locally; waiting for Mac (\(desc))"
                        break
                    }
                }
                if !succeeded { break }
            }
        }
    }

    func cancelSync() {
        syncTask?.cancel()
    }

    private func authorizedSession() throws -> (base: URL, token: String, session: URLSession) {
        let address = endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let secret = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let parts = URLComponents(string: address),
              parts.scheme == "https", let host = parts.host,
              let base = parts.url, secret.count >= 32 else {
            throw TransferError.message("Pair Mac receiver before connecting")
        }
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 30
        config.httpShouldSetCookies = false
        let delegate = ReceiverSessionDelegate(expectedHost: host, pinnedCADER: pinnedCACertDER)
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        return (base, secret, session)
    }

    private func authorizedRequest(pathComponents: [String], method: String = "GET", body: Data? = nil) async throws -> (Data, Int) {
        let ctx = try authorizedSession()
        defer { ctx.session.invalidateAndCancel() }
        let url = pathComponents.reduce(ctx.base) { $0.appendingPathComponent($1) }
        var req = URLRequest(url: url)
        req.httpMethod = method
        req.setValue("Bearer " + ctx.token, forHTTPHeaderField: "Authorization")
        if let body {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = body
        }
        let (data, response) = try await ctx.session.data(for: req)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(code) else {
            struct DetailReply: Decodable { let detail: String? }
            if let detail = (try? JSONDecoder().decode(DetailReply.self, from: data))?.detail, !detail.isEmpty {
                throw TransferError.httpStatus(code, "Mac HTTP \(code): \(detail)")
            }
            throw TransferError.httpStatus(code, "Mac HTTP \(code)")
        }
        return (data, code)
    }

    func fetchRoomGeometries() async throws -> [RoomGeometrySummary] {
        let (data, _) = try await authorizedRequest(pathComponents: ["v1", "room-geometries"])
        return try JSONDecoder().decode(RoomGeometryListReply.self, from: data).geometries
    }

    func fetchRoomGeometry(name: String) async throws -> RoomGeometryModel {
        let (data, _) = try await authorizedRequest(pathComponents: ["v1", "room-geometry", name])
        return try JSONDecoder().decode(RoomGeometryModel.self, from: data)
    }

    func submitRoomAnnotation(name: String, annotation: RoomAnnotationSubmission) async throws -> RoomAnnotationReply {
        let payload = try JSONEncoder().encode(annotation)
        let (data, _) = try await authorizedRequest(
            pathComponents: ["v1", "room-geometry", name, "annotations"],
            method: "POST", body: payload
        )
        return try JSONDecoder().decode(RoomAnnotationReply.self, from: data)
    }

    func sendRoomPlan(sessionID: UUID, label: String, jsonData: Data) async throws -> String {
        let roomObject = try JSONSerialization.jsonObject(with: jsonData)
        let body: [String: Any] = [
            "session_id": sessionID.uuidString.lowercased(),
            "label": label,
            "roomplan": roomObject,
        ]
        let payload = try JSONSerialization.data(withJSONObject: body)
        let (data, _) = try await authorizedRequest(pathComponents: ["v1", "roomplan"], method: "POST", body: payload)
        struct Reply: Decodable { let file: String? }
        let reply = try? JSONDecoder().decode(Reply.self, from: data)
        return reply?.file ?? "\(sessionID.uuidString.lowercased()).roomplan.json"
    }
}

struct TransferView: View {
    @Environment(\.dismiss) private var dismiss
    @ObservedObject var manager: AutoTransferManager

    var body: some View {
        NavigationStack {
            Form {
                Section("Auto-Transfer") {
                    Toggle("Auto-send finished scans over LAN", isOn: $manager.autoUploadEnabled)
                    Text(manager.status).font(.caption)
                    if let err = manager.lastError {
                        Text(err).font(.caption2).foregroundStyle(.orange)
                    }
                    if manager.isSyncing {
                        ProgressView(value: manager.fraction)
                        Button("Cancel", role: .cancel) { manager.cancelSync() }
                    } else {
                        Button("Sync all pending (\(manager.pendingFolders.count))") {
                            manager.syncPendingSessions()
                        }
                        .disabled(!manager.isConfigured || manager.pendingFolders.isEmpty)
                    }
                }
                if !manager.discoveredMacs.isEmpty {
                    Section("Discovered Macs (Bonjour)") {
                        ForEach(manager.discoveredMacs) { mac in
                            Button {
                                manager.endpoint = mac.endpoint
                            } label: {
                                HStack {
                                    VStack(alignment: .leading) {
                                        Text(mac.name).font(.subheadline.weight(.medium))
                                        Text(mac.endpoint).font(.caption).foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    if manager.endpoint == mac.endpoint {
                                        Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                                    }
                                }
                            }
                        }
                    }
                }
                Section("Mac receiver") {
                    TextField("https://mac-address:8766", text: $manager.endpoint)
                        .keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled()
                    SecureField("Pairing token", text: $manager.token)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                    Text(manager.pinnedCACertDER != nil
                         ? "Mac CA pinned in Keychain ✓. Token also stored in Keychain."
                         : "Saved securely in Keychain. Scan the Pairing QR from ScanMerge3D Mac Studio to pin the Mac CA automatically.")
                        .font(.caption2).foregroundStyle(.secondary)
                }
                Section("Finished captures (\(manager.folders.count))") {
                    Picker("Scan", selection: $manager.selected) {
                        Text("Choose").tag(nil as URL?)
                        ForEach(manager.folders, id: \.self) { p in
                            let synced = manager.isUploaded(p) ? " ✓" : " • pending"
                            Text(manager.labelForFolder(p) + synced).tag(Optional(p))
                        }
                    }
                    Button("Send / re-verify selected") { manager.syncSelectedNow() }
                        .disabled(manager.isSyncing || manager.selected == nil || !manager.isConfigured)
                    Button("Refresh list") { manager.refreshFolders() }
                    Button("Reset local sync markers", role: .destructive) { manager.clearUploadedHistory() }
                        .disabled(manager.isSyncing || manager.uploadedSessionIDs.isEmpty)
                }
            }
            .navigationTitle("Transfer to Mac")
            .toolbar { ToolbarItem(placement: .cancellationAction) {
                Button("Close") { dismiss() }.disabled(manager.isSyncing)
            }}
            .interactiveDismissDisabled(manager.isSyncing)
            .onAppear {
                manager.startDiscovery()
                manager.refreshFolders()
            }
        }
    }
}
