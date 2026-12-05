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
    uint _pad0;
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

    float val = 0.0f;
    float w = 0.0f;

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
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
}

struct ViewRecordSwift {
    var p0: Float; var p1: Float; var p2: Float; var p3: Float
    var p4: Float; var p5: Float; var p6: Float; var p7: Float
    var p8: Float; var p9: Float; var p10: Float; var p11: Float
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
    var depthBuf: MTLBuffer
    var confBuf: MTLBuffer
}

private func readExact(_ fh: FileHandle, count: Int) -> Data? {
    var collected = Data()
    collected.reserveCapacity(count)
    while collected.count < count {
        let chunk = fh.readData(ofLength: count - collected.count)
        if chunk.isEmpty { return nil }
        collected.append(chunk)
    }
    return collected
}

private func readU32(_ fh: FileHandle) -> UInt32? {
    guard let d = readExact(fh, count: 4) else { return nil }
    return d.withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
}

private func writeExact(_ fh: FileHandle, data: Data) {
    fh.write(data)
}

private func runServer() throws {
    guard let device = MTLCreateSystemDefaultDevice(),
          let queue = device.makeCommandQueue() else {
        throw NSError(domain: "MetalTSDF", code: 1, userInfo: [NSLocalizedDescriptionKey: "No Metal GPU available"])
    }
    let library = try device.makeLibrary(source: tsdfKernelSource, options: nil)
    guard let fn = library.makeFunction(name: "integrate_tsdf_views") else {
        throw NSError(domain: "MetalTSDF", code: 2, userInfo: [NSLocalizedDescriptionKey: "Missing Metal kernel"])
    }
    let pipeline = try device.makeComputePipelineState(function: fn)

    let stdinFH = FileHandle.standardInput
    let stdoutFH = FileHandle.standardOutput

    var frames = [UInt32: RegisteredFrame]()
    var valBuf: MTLBuffer? = nil
    var weightBuf: MTLBuffer? = nil
    var bufCapacityBytes = 0

    let ack = Data([1])

    while let cmd = readU32(stdinFH) {
        switch cmd {
        case 0:
            return

        case 1:
            guard let frameId = readU32(stdinFH),
                  let w = readU32(stdinFH),
                  let h = readU32(stdinFH) else { return }
            let pix = Int(w) * Int(h)
            guard let depthData = readExact(stdinFH, count: pix * 4),
                  let confData = readExact(stdinFH, count: pix) else { return }
            guard let dBuf = depthData.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: pix * 4, options: .storageModeShared) }),
                  let cBuf = confData.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: pix, options: .storageModeShared) }) else {
                throw NSError(domain: "MetalTSDF", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed allocating frame GPU buffer"])
            }
            frames[frameId] = RegisteredFrame(w: w, h: h, depthBuf: dBuf, confBuf: cBuf)
            writeExact(stdoutFH, data: ack)

        case 2:
            guard let hdr = readExact(stdinFH, count: 28) else { return }
            let nx = hdr.withUnsafeBytes { $0.load(fromByteOffset: 0, as: UInt32.self).littleEndian }
            let ny = hdr.withUnsafeBytes { $0.load(fromByteOffset: 4, as: UInt32.self).littleEndian }
            let nz = hdr.withUnsafeBytes { $0.load(fromByteOffset: 8, as: UInt32.self).littleEndian }
            let trunc = hdr.withUnsafeBytes { $0.load(fromByteOffset: 12, as: Float.self) }
            let minConf = hdr.withUnsafeBytes { $0.load(fromByteOffset: 16, as: Int32.self).littleEndian }
            let numViews = hdr.withUnsafeBytes { $0.load(fromByteOffset: 20, as: UInt32.self).littleEndian }
            let _ = hdr.withUnsafeBytes { $0.load(fromByteOffset: 24, as: UInt32.self).littleEndian }

            let viewStride = 68
            guard let viewsRaw = readExact(stdinFH, count: Int(numViews) * viewStride) else { return }

            var records = [ViewRecordSwift]()
            var activeFrames = [RegisteredFrame]()
            records.reserveCapacity(Int(numViews))
            viewsRaw.withUnsafeBytes { ptr in
                for vi in 0..<Int(numViews) {
                    let base = vi * viewStride
                    let frameId = ptr.load(fromByteOffset: base, as: UInt32.self).littleEndian
                    let wRgb = ptr.load(fromByteOffset: base + 4, as: UInt32.self).littleEndian
                    let hRgb = ptr.load(fromByteOffset: base + 8, as: UInt32.self).littleEndian
                    let wD = ptr.load(fromByteOffset: base + 12, as: UInt32.self).littleEndian
                    let hD = ptr.load(fromByteOffset: base + 16, as: UInt32.self).littleEndian
                    guard let fr = frames[frameId], fr.w == wD, fr.h == hD else { continue }
                    activeFrames.append(fr)
                    let mOff = base + 20
                    records.append(ViewRecordSwift(
                        p0: ptr.load(fromByteOffset: mOff + 0, as: Float.self),
                        p1: ptr.load(fromByteOffset: mOff + 4, as: Float.self),
                        p2: ptr.load(fromByteOffset: mOff + 8, as: Float.self),
                        p3: ptr.load(fromByteOffset: mOff + 12, as: Float.self),
                        p4: ptr.load(fromByteOffset: mOff + 16, as: Float.self),
                        p5: ptr.load(fromByteOffset: mOff + 20, as: Float.self),
                        p6: ptr.load(fromByteOffset: mOff + 24, as: Float.self),
                        p7: ptr.load(fromByteOffset: mOff + 28, as: Float.self),
                        p8: ptr.load(fromByteOffset: mOff + 32, as: Float.self),
                        p9: ptr.load(fromByteOffset: mOff + 36, as: Float.self),
                        p10: ptr.load(fromByteOffset: mOff + 40, as: Float.self),
                        p11: ptr.load(fromByteOffset: mOff + 44, as: Float.self),
                        depthPtr: fr.depthBuf.gpuAddress,
                        confPtr: fr.confBuf.gpuAddress,
                        wRgb: wRgb, hRgb: hRgb, wDepth: wD, hDepth: hD
                    ))
                }
            }

            let totalVoxels = Int(nx) * Int(ny) * Int(nz)
            let neededBytes = max(4, totalVoxels * 4)
            if neededBytes > bufCapacityBytes {
                valBuf = device.makeBuffer(length: neededBytes, options: .storageModeShared)
                weightBuf = device.makeBuffer(length: neededBytes, options: .storageModeShared)
                bufCapacityBytes = neededBytes
            }
            guard let vBuf = valBuf, let wBuf = weightBuf else {
                throw NSError(domain: "MetalTSDF", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed allocating TSDF volume buffer"])
            }

            if records.isEmpty {
                memset(vBuf.contents(), 0, totalVoxels * 4)
                memset(wBuf.contents(), 0, totalVoxels * 4)
            } else {
                var tileParams = TileParamsSwift(
                    nx: nx, ny: ny, nz: nz, numViews: UInt32(records.count),
                    trunc: trunc, minConfidence: minConf
                )
                guard let viewsBuf = records.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: MemoryLayout<ViewRecordSwift>.stride * records.count, options: .storageModeShared) }),
                      let cmdBuf = queue.makeCommandBuffer(),
                      let enc = cmdBuf.makeComputeCommandEncoder() else {
                    throw NSError(domain: "MetalTSDF", code: 5, userInfo: [NSLocalizedDescriptionKey: "Failed creating Metal compute pass"])
                }
                enc.setComputePipelineState(pipeline)
                enc.setBytes(&tileParams, length: MemoryLayout<TileParamsSwift>.stride, index: 0)
                enc.setBuffer(viewsBuf, offset: 0, index: 1)
                enc.setBuffer(vBuf, offset: 0, index: 2)
                enc.setBuffer(wBuf, offset: 0, index: 3)
                for fr in activeFrames {
                    enc.useResource(fr.depthBuf, usage: .read)
                    enc.useResource(fr.confBuf, usage: .read)
                }
                let tgSize = MTLSize(width: min(pipeline.maxTotalThreadsPerThreadgroup, 256), height: 1, depth: 1)
                let gridSize = MTLSize(width: totalVoxels, height: 1, depth: 1)
                enc.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
                enc.endEncoding()
                cmdBuf.commit()
                cmdBuf.waitUntilCompleted()
                if let err = cmdBuf.error { throw err }
            }

            var outLen = UInt64(totalVoxels * 4).littleEndian
            let lenData = withUnsafeBytes(of: &outLen) { Data($0) }
            writeExact(stdoutFH, data: lenData)
            writeExact(stdoutFH, data: Data(bytesNoCopy: vBuf.contents(), count: totalVoxels * 4, deallocator: .none))
            writeExact(stdoutFH, data: Data(bytesNoCopy: wBuf.contents(), count: totalVoxels * 4, deallocator: .none))

        case 3:
            frames.removeAll()
            writeExact(stdoutFH, data: ack)

        default:
            throw NSError(domain: "MetalTSDF", code: 6, userInfo: [NSLocalizedDescriptionKey: "Unknown command \(cmd)"])
        }
    }
}

let args = Array(CommandLine.arguments.dropFirst())
do {
    if args == ["--check"] {
        let dev = MTLCreateSystemDefaultDevice()
        let payload: [String: Any] = ["event": "capability", "metal": dev != nil, "device": dev?.name ?? ""]
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        print(String(data: data, encoding: .utf8) ?? "{}")
        exit(dev != nil ? 0 : 2)
    } else if args.count == 3 && args[0] == "--usdz-to-glb" {
        try convertUSDZToGLB(
            inputURL: URL(fileURLWithPath: args[1]),
            outputURL: URL(fileURLWithPath: args[2])
        )
    } else if args.isEmpty || args == ["--server"] {
        try runServer()
    } else {
        fputs("Usage: scanmerge-metal-tsdf [--check | --server | --usdz-to-glb INPUT.usdz OUTPUT.glb]\n", stderr)
        exit(2)
    }
} catch {
    fputs("Error: \(error)\n", stderr)
    exit(1)
}
