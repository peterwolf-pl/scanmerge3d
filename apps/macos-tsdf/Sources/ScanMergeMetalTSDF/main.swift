import Foundation
import Metal

private let tsdfKernelSource = """
#include <metal_stdlib>
using namespace metal;

struct TileParams {
    uint nx;
    uint ny;
    uint nz;
    uint numViews;
    float trunc;
    int minConfidence;
    uint continued;
    uint _pad1;
};

struct ViewRecord {
    float p0, p1, p2, p3;
    float p4, p5, p6, p7;
    float p8, p9, p10, p11;
    uint64_t depthPtr;
    uint64_t confPtr;
    uint wRgb;
    uint hRgb;
    uint wDepth;
    uint hDepth;
};

kernel void integrate_tsdf_views(
    constant TileParams& params [[buffer(0)]],
    device const ViewRecord* views [[buffer(1)]],
    device float* values [[buffer(2)]],
    device float* weights [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = params.nx * params.ny * params.nz;
    if (gid >= total) return;

    uint nz = params.nz;
    uint nyz = params.ny * nz;
    uint i = gid / nyz;
    uint rem = gid - i * nyz;
    uint j = rem / nz;
    uint k = rem - j * nz;

    float fi = float(i);
    float fj = float(j);
    float fk = float(k);
    float trunc = params.trunc;
    float zMax = 5.0f + trunc;
    int minConf = params.minConfidence;

    float val = params.continued ? values[gid] : 0.0f;
    float w = params.continued ? weights[gid] : 0.0f;

    for (uint v = 0; v < params.numViews; v++) {
        ViewRecord vr = views[v];
        float qz = vr.p8 * fi + vr.p9 * fj + vr.p10 * fk + vr.p11;
        if (!isfinite(qz) || qz <= 0.15f || qz > zMax) continue;

        float qx = vr.p0 * fi + vr.p1 * fj + vr.p2 * fk + vr.p3;
        float qy = vr.p4 * fi + vr.p5 * fj + vr.p6 * fk + vr.p7;

        float sx = float(vr.wDepth) / float(vr.wRgb);
        float sy = float(vr.hDepth) / float(vr.hRgb);
        float u = (qx / qz + 0.5f) * sx - 0.5f;
        float vv = (qy / qz + 0.5f) * sy - 0.5f;

        if (u < -0.5f || u >= float(vr.wDepth) - 0.5f || vv < -0.5f || vv >= float(vr.hDepth) - 0.5f) {
            continue;
        }

        int ui = clamp(int(floor(u + 0.5f)), 0, int(vr.wDepth) - 1);
        int vi = clamp(int(floor(vv + 0.5f)), 0, int(vr.hDepth) - 1);
        int wD = int(vr.wDepth);
        int hD = int(vr.hDepth);
        int pixIdx = vi * wD + ui;

        device const float* depthBuf = reinterpret_cast<device const float*>(vr.depthPtr);
        device const uint8_t* confBuf = reinterpret_cast<device const uint8_t*>(vr.confPtr);

        float d = depthBuf[pixIdx];
        uint8_t c = confBuf[pixIdx];
        if (!isfinite(d) || d < 0.15f || d > 5.0f || int(c) < minConf || int(c) > 2) continue;

        int up = max(0, vi - 1);
        int dn = min(hD - 1, vi + 1);
        int lf = max(0, ui - 1);
        int rt = min(wD - 1, ui + 1);
        float d0 = depthBuf[up * wD + ui];
        float d1 = depthBuf[dn * wD + ui];
        float d2 = depthBuf[vi * wD + lf];
        float d3 = depthBuf[vi * wD + rt];
        if (!isfinite(d0) || !isfinite(d1) || !isfinite(d2) || !isfinite(d3)) continue;
        float jMax = max(max(fabs(d - d0), fabs(d - d1)), max(fabs(d - d2), fabs(d - d3)));
        if (jMax > max(0.06f, 0.04f * d)) continue;

        float sdf = d - qz;
        if (sdf < -trunc) continue;

        float obs = clamp(sdf / trunc, -1.0f, 1.0f);
        float confW = (c == 0) ? 0.25f : ((c == 1) ? 0.5f : 1.0f);
        float rangeW = clamp(1.5f / max(d, 1.0f), 0.35f, 1.0f);
        float add = confW * rangeW;

        float nextW = w + add;
        val = (val * w + obs * add) / nextW;
        w = nextW;
    }

    values[gid] = val;
    weights[gid] = w;
}
"""

struct TileParamsSwift {
    var nx: UInt32
    var ny: UInt32
    var nz: UInt32
    var numViews: UInt32
    var trunc: Float
    var minConfidence: Int32
    var continued: UInt32 = 0
    var _pad1: UInt32 = 0
}

struct ViewRecordSwift {
    var p0: Float = 0; var p1: Float = 0; var p2: Float = 0; var p3: Float = 0
    var p4: Float = 0; var p5: Float = 0; var p6: Float = 0; var p7: Float = 0
    var p8: Float = 0; var p9: Float = 0; var p10: Float = 0; var p11: Float = 0
    var depthPtr: UInt64
    var confPtr: UInt64
    var wRgb: UInt32
    var hRgb: UInt32
    var wDepth: UInt32
    var hDepth: UInt32
}

struct RegisteredFrame {
    var w: UInt32
    var h: UInt32
    var buffer: MTLBuffer
}

// v2 is a local little-endian protocol. A failed operation closes the session;
// the client must discard all resident IDs and the unfinished tile.
private struct WorkerError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

private func input(_ ptr: UnsafeMutableRawPointer, _ count: Int) throws {
    var offset = 0
    while offset < count {
        let n = Darwin.read(STDIN_FILENO, ptr + offset, count - offset)
        if n < 0 && errno == EINTR { continue }
        guard n > 0 else { throw WorkerError("truncated worker request") }
        offset += n
    }
}

private func readNumber<T: FixedWidthInteger>(_ type: T.Type) throws -> T {
    var n: T = 0
    try withUnsafeMutableBytes(of: &n) { try input($0.baseAddress!, $0.count) }
    return T(littleEndian: n)
}

private func outputNumber<T: FixedWidthInteger>(_ value: T) {
    var n = value.littleEndian
    withUnsafeBytes(of: &n) { FileHandle.standardOutput.write(Data($0)) }
}

private func pressure() -> Int32 {
    var level: Int32 = 0
    var size = MemoryLayout.size(ofValue: level)
    return sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0 ? level : 0
}

private func capabilities(_ device: MTLDevice?) -> [String: Any] {
    ["protocol": 2, "metal": device != nil, "device": device?.name ?? "",
     "physical_memory": ProcessInfo.processInfo.physicalMemory,
     "recommended_working_set": device?.recommendedMaxWorkingSetSize ?? 0,
     "max_buffer_length": device?.maxBufferLength ?? 0,
     "page_bytes": Int(getpagesize()), "pressure": pressure(), "max_views": 64]
}

private func runServer() throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw WorkerError("No Metal GPU available")
    }
    let library = try device.makeLibrary(source: tsdfKernelSource, options: nil)
    guard let fn = library.makeFunction(name: "integrate_tsdf_views") else {
        throw WorkerError("Missing Metal kernel")
    }
    let pipeline = try device.makeComputePipelineState(function: fn)
    let hello = try JSONSerialization.data(withJSONObject: capabilities(device))
    outputNumber(UInt32(hello.count))
    FileHandle.standardOutput.write(hello)

    let page = Int(getpagesize())
    func charge(_ n: Int) -> Int { ((n + page - 1) / page) * page }
    var budget = 0
    var frames = [UInt32: RegisteredFrame]()
    var resident = 0
    var work: MTLBuffer?
    var volumeBytes = 0, planeStride = 0
    var shape = SIMD3<UInt32>(0, 0, 0)
    var accumulated = false

    func checkedBuffer(_ bytes: Int) throws -> MTLBuffer {
        guard bytes > 0, bytes <= device.maxBufferLength,
              let buf = device.makeBuffer(length: bytes, options: .storageModeShared),
              buf.allocatedSize <= bytes else { throw WorkerError("Metal allocation failed or exceeds charged bytes") }
        return buf
    }
    func ack() {
        outputNumber(UInt32(1))
        outputNumber(UInt32(frames.count))
        outputNumber(UInt64(resident))
        outputNumber(UInt64(work?.length ?? 0))
        outputNumber(UInt64(device.currentAllocatedSize))
    }
    while true {
        let cmd = try readNumber(UInt32.self)
        if cmd == 0 { return }
        // Drain command-buffer/resource autoreleases between synchronous requests.
        try autoreleasepool {
            switch cmd {
            case 1: // set budget and prepare/reset a tile; 0x0x0 just configures registration
                let cap = try readNumber(UInt64.self)
                let nx = try readNumber(UInt32.self), ny = try readNumber(UInt32.self), nz = try readNumber(UInt32.self)
                guard cap > 0, cap <= min(2 << 30, device.recommendedMaxWorkingSetSize),
                      nx <= 8_000_000, ny <= 8_000_000, nz <= 8_000_000,
                      UInt64(nx) * UInt64(ny) <= 8_000_000,
                      UInt64(nx) * UInt64(ny) * UInt64(nz) <= 8_000_000 else { throw WorkerError("Invalid tile budget") }
                budget = Int(cap)
                shape = SIMD3(nx, ny, nz)
                volumeBytes = Int(nx) * Int(ny) * Int(nz) * 4
                planeStride = charge(volumeBytes)
                let need = volumeBytes == 0 ? 0 : 2 * planeStride + charge(64 * MemoryLayout<ViewRecordSwift>.stride)
                guard resident + need <= budget else { throw WorkerError("Tile exceeds budget") }
                if work?.length != need {
                    work = nil
                    if need > 0 { work = try checkedBuffer(need) }
                }
                accumulated = false
                ack()
            case 4: // batch register (one ACK commits all IDs)
                let count = try readNumber(UInt32.self)
                guard (1...64).contains(count) else { throw WorkerError("Invalid registration count") }
                for _ in 0..<count {
                    let id = try readNumber(UInt32.self), w = try readNumber(UInt32.self), h = try readNumber(UInt32.self)
                    guard (1...8192).contains(w), (1...8192).contains(h), frames[id] == nil else {
                        throw WorkerError("Invalid registration")
                    }
                    let pix = Int(w) * Int(h)
                    let bytes = charge(pix * 5)
                    guard bytes <= budget - resident - (work?.length ?? 0) else { throw WorkerError("Frame budget exceeded") }
                    let buf = try checkedBuffer(bytes)
                    try input(buf.contents(), pix * 5)
                    frames[id] = RegisteredFrame(w: w, h: h, buffer: buf)
                    resident += bytes
                }
                ack()
            case 5: // release acknowledged only after the previous compute has finished
                let count = try readNumber(UInt32.self)
                guard count <= UInt32(frames.count) else { throw WorkerError("Bad release count") }
                for _ in 0..<count {
                    let id = try readNumber(UInt32.self)
                    guard let fr = frames.removeValue(forKey: id) else { throw WorkerError("Unknown release ID") }
                    resident -= fr.buffer.length
                }
                ack()
            case 2: // accumulate in original view order, with reusable packed volume/view storage
                let trunc = Float(bitPattern: try readNumber(UInt32.self))
                let conf = try readNumber(Int32.self), count = try readNumber(UInt32.self)
                guard let work, trunc.isFinite, trunc > 0, (0...2).contains(conf), (1...64).contains(count),
                      let cm = queue.makeCommandBuffer(), let enc = cm.makeComputeCommandEncoder() else {
                    throw WorkerError("Invalid integration or compute allocation")
                }
                let viewOffset = 2 * planeStride
                let records = (work.contents() + viewOffset).assumingMemoryBound(to: ViewRecordSwift.self)
                for i in 0..<Int(count) {
                    let id = try readNumber(UInt32.self), wRGB = try readNumber(UInt32.self), hRGB = try readNumber(UInt32.self)
                    let w = try readNumber(UInt32.self), h = try readNumber(UInt32.self)
                    guard wRGB > 0, hRGB > 0, let fr = frames[id], fr.w == w, fr.h == h else { throw WorkerError("Missing/mismatched frame") }
                    var vr = ViewRecordSwift(depthPtr: fr.buffer.gpuAddress,
                                             confPtr: fr.buffer.gpuAddress + UInt64(w) * UInt64(h) * 4,
                                             wRgb: wRGB, hRgb: hRGB, wDepth: w, hDepth: h)
                    // The twelve little-endian projection floats are the first 48 bytes of the GPU record.
                    try withUnsafeMutableBytes(of: &vr) { try input($0.baseAddress!, 48) }
                    records[i] = vr
                    enc.useResource(fr.buffer, usage: .read)
                }
                var params = TileParamsSwift(nx: shape.x, ny: shape.y, nz: shape.z, numViews: count,
                                            trunc: trunc, minConfidence: conf, continued: accumulated ? 1 : 0)
                enc.setComputePipelineState(pipeline)
                enc.setBytes(&params, length: MemoryLayout<TileParamsSwift>.stride, index: 0)
                enc.setBuffer(work, offset: viewOffset, index: 1)
                enc.setBuffer(work, offset: 0, index: 2)
                enc.setBuffer(work, offset: planeStride, index: 3)
                enc.dispatchThreads(MTLSize(width: volumeBytes / 4, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: min(pipeline.maxTotalThreadsPerThreadgroup, 256), height: 1, depth: 1))
                enc.endEncoding()
                cm.commit()
                cm.waitUntilCompleted()
                if let err = cm.error { throw err }
                accumulated = true
                ack()
            case 6: // read only a finished tile (no accumulation round-trip between batches)
                guard accumulated, let work else { throw WorkerError("No integrated tile") }
                outputNumber(UInt64(volumeBytes))
                for offset in [0, planeStride] {
                    FileHandle.standardOutput.write(Data(bytesNoCopy: work.contents() + offset, count: volumeBytes, deallocator: .none))
                }
            case 7:
                outputNumber(pressure())
            default:
                throw WorkerError("Unknown v2 command")
            }
        }
    }
}

let args = Array(CommandLine.arguments.dropFirst())
do {
    if args == ["--check"] {
        let dev = MTLCreateSystemDefaultDevice()
        let payload = capabilities(dev)
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        print(String(data: data, encoding: .utf8) ?? "{}")
        exit(dev != nil ? 0 : 2)
    } else if args.count == 3 && args[0] == "--usdz-to-glb" {
        try convertUSDZToGLB(
            inputURL: URL(fileURLWithPath: args[1]),
            outputURL: URL(fileURLWithPath: args[2])
        )
    } else if args == ["--server-v2"] {
        try runServer()
    } else {
        fputs("Usage: scanmerge-metal-tsdf [--check | --server-v2 | --usdz-to-glb INPUT.usdz OUTPUT.glb]\n", stderr)
        exit(2)
    }
} catch {
    fputs("Error: \(error)\n", stderr)
    exit(1)
}
