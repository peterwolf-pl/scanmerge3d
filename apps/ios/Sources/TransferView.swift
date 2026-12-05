import SwiftUI
import Foundation
import CryptoKit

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
}
private struct PublishReply: Decodable {
    let session_id: String
    let published: Bool
}
private struct FileReply: Decodable { let verified: Bool }
private struct TransferManifest: Decodable {
    let session_id: String
    let state: String
}
private enum TransferError: LocalizedError {
    case message(String)
    var errorDescription: String? {
        switch self { case .message(let text): return text }
    }
}

private enum CaptureTransfer {
    static func offer(for root: URL) throws -> TransferOffer {
        let fm = FileManager.default
        let manifest = try JSONDecoder().decode(TransferManifest.self,
            from: Data(contentsOf: root.appendingPathComponent("manifest.json")))
        guard manifest.state == "complete", let id = UUID(uuidString: manifest.session_id) else {
            throw TransferError.message("Select a finished capture")
        }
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
        return TransferOffer(session_id: id.uuidString.lowercased(),
                             files: entries.sorted { $0.path < $1.path })
    }

    static func send(root: URL, endpoint: String, token: String,
                     progress: @escaping @Sendable (String, Double) async -> Void) async throws {
        guard let parts = URLComponents(string: endpoint),
              parts.scheme == "https", parts.host != nil,
              parts.user == nil, parts.password == nil, parts.query == nil,
              parts.fragment == nil, ["", "/"].contains(parts.path),
              let base = parts.url, token.count >= 32 else {
            throw TransferError.message("Enter HTTPS receiver address and pairing token")
        }
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 90
        config.timeoutIntervalForResource = 600
        config.httpShouldSetCookies = false
        let session = URLSession(configuration: config, delegate: NoRedirect(), delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        func request(_ path: String, method: String) -> URLRequest {
            let url = path.split(separator: "/").reduce(base) { $0.appendingPathComponent(String($1)) }
            var r = URLRequest(url: url)
            r.httpMethod = method
            r.setValue("Bearer " + token, forHTTPHeaderField: "Authorization")
            return r
        }
        func check(_ response: URLResponse) throws {
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                throw TransferError.message("Receiver HTTP " + String((response as? HTTPURLResponse)?.statusCode ?? 0))
            }
        }
        await progress("Calculating file checksums", 0)
        let offer = try await Task.detached(priority: .utility) { try Self.offer(for: root) }.value
        var offerRequest = request("v1/offer", method: "POST")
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
        let total = offer.files.reduce(0) { $0 + Int64($1.size) }
        var sent = offer.files.filter { !missing.contains($0.path) }.reduce(0) { $0 + Int64($1.size) }
        for name in reply.missing {
            try Task.checkCancellation()
            guard let file = files[name] else { throw TransferError.message("Unknown file") }
            await progress("Sending " + name, Double(sent)/Double(max(total,1)))
            var r = request("v1/session/" + offer.session_id + "/file/" + name, method: "PUT")
            r.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
            let (data, response) = try await session.upload(for: r, fromFile: root.appendingPathComponent(name))
            try check(response)
            guard try JSONDecoder().decode(FileReply.self, from: data).verified else {
                throw TransferError.message("File not verified")
            }
            sent += Int64(file.size)
        }
        await progress("Mac verifying and publishing", 0.99)
        let (data, published) = try await session.data(for: request("v1/session/" + offer.session_id + "/publish", method: "POST"))
        try check(published)
        let result = try JSONDecoder().decode(PublishReply.self, from: data)
        guard result.published, result.session_id == offer.session_id else {
            throw TransferError.message("Publication not confirmed")
        }
        await progress("Verified on Mac; original retained on iPhone", 1)
    }
}

/// Do not forward the pairing token to a redirected endpoint.
private final class NoRedirect: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

struct TransferView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var endpoint = ""
    @State private var token = ""
    @State private var folders: [URL] = []
    @State private var selected: URL?
    @State private var task: Task<Void, Never>?
    @State private var status = "Select a complete scan"
    @State private var fraction = 0.0

    var body: some View {
        NavigationStack {
            Form {
                Section("Mac receiver") {
                    TextField("https://mac-address:8766", text: $endpoint)
                        .keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled()
                    SecureField("Pairing token", text: $token)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                }
                Section("Finished captures") {
                    Picker("Scan", selection: $selected) {
                        Text("Choose").tag(nil as URL?)
                        ForEach(folders, id: \.self) { p in
                            Text(p.deletingPathExtension().lastPathComponent).tag(Optional(p))
                        }
                    }
                    Button("Refresh", action: refresh)
                }
                Section("Transfer") {
                    ProgressView(value: fraction)
                    Text(status).font(.caption)
                    Button("Send / resume") { start() }
                        .disabled(task != nil || selected == nil)
                    if task != nil { Button("Cancel", role: .cancel) { task?.cancel() } }
                }
            }
            .navigationTitle("Transfer to Mac")
            .toolbar { ToolbarItem(placement: .cancellationAction) {
                Button("Close") { dismiss() }.disabled(task != nil)
            }}
            .interactiveDismissDisabled(task != nil)
            .onAppear(perform: refresh)
        }
    }

    private func refresh() {
        guard task == nil else { return }
        do {
            let docs = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                   appropriateFor: nil, create: false)
            folders = try FileManager.default.contentsOfDirectory(at: docs, includingPropertiesForKeys: [.isDirectoryKey])
                .filter { p in
                    guard p.pathExtension == "scanmerge",
                          let data = try? Data(contentsOf: p.appendingPathComponent("manifest.json")),
                          let m = try? JSONDecoder().decode(TransferManifest.self, from: data) else { return false }
                    return m.state == "complete"
                }.sorted { $0.lastPathComponent < $1.lastPathComponent }
            if let current = selected, !folders.contains(current) { selected = nil }
        } catch { status = error.localizedDescription }
    }

    private func start() {
        guard let root = selected else { return }
        let address = endpoint, secret = token
        fraction = 0
        task = Task {
            defer { task = nil }
            do {
                try await CaptureTransfer.send(root: root, endpoint: address, token: secret) { text, value in
                    await MainActor.run { status = text; fraction = value }
                }
            } catch {
                status = Task.isCancelled ? "Cancelled; resume later" : error.localizedDescription
            }
        }
    }
}
