import Foundation
import CoreGraphics
import ImageIO
import ModelIO
import UniformTypeIdentifiers
import simd

struct GLBPrimitiveSpec {
    var posAcc: Int
    var uvAcc: Int?
    var idxAcc: Int
    var matIdx: Int
}

private func encodePNG(_ cgImage: CGImage) -> Data? {
    let data = NSMutableData()
    guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
        return nil
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    guard CGImageDestinationFinalize(dest) else { return nil }
    return data as Data
}

private func appendBytes(_ buf: inout Data, _ bytes: UnsafeRawBufferPointer) -> (offset: Int, length: Int) {
    let pad = (-buf.count) & 3
    if pad > 0 { buf.append(Data(count: pad)) }
    let off = buf.count
    if let base = bytes.baseAddress, bytes.count > 0 {
        buf.append(base.assumingMemoryBound(to: UInt8.self), count: bytes.count)
    }
    return (off, bytes.count)
}

private func appendData(_ buf: inout Data, _ src: Data) -> (offset: Int, length: Int) {
    return src.withUnsafeBytes { appendBytes(&buf, $0) }
}

private func extractVec3Attribute(_ mesh: MDLMesh, name: String) -> [SIMD3<Float>]? {
    guard let attr = mesh.vertexAttributeData(forAttributeNamed: name, as: .float3) else { return nil }
    let count = mesh.vertexCount
    var out = [SIMD3<Float>](repeating: .zero, count: count)
    let ptr = attr.dataStart
    let stride = attr.stride
    for i in 0..<count {
        let p = ptr.advanced(by: i * stride).assumingMemoryBound(to: Float.self)
        out[i] = SIMD3<Float>(p[0], p[1], p[2])
    }
    return out
}

private func extractVec2Attribute(_ mesh: MDLMesh, name: String) -> [SIMD2<Float>]? {
    guard let attr = mesh.vertexAttributeData(forAttributeNamed: name, as: .float2) else { return nil }
    let count = mesh.vertexCount
    var out = [SIMD2<Float>](repeating: .zero, count: count)
    let ptr = attr.dataStart
    let stride = attr.stride
    for i in 0..<count {
        let p = ptr.advanced(by: i * stride).assumingMemoryBound(to: Float.self)
        // Flip V from USD bottom-left UV origin to glTF 2.0 top-left UV origin.
        out[i] = SIMD2<Float>(p[0], 1.0 - p[1])
    }
    return out
}

private func extractIndices(_ submesh: MDLSubmesh) -> [UInt32] {
    let map = submesh.indexBuffer.map()
    let raw = map.bytes
    let count = submesh.indexCount
    var indices = [UInt32]()
    indices.reserveCapacity(count)
    switch submesh.indexType {
    case .uInt16, .uint16:
        let p = raw.assumingMemoryBound(to: UInt16.self)
        for i in 0..<count { indices.append(UInt32(p[i])) }
    case .uInt32, .uint32:
        let p = raw.assumingMemoryBound(to: UInt32.self)
        for i in 0..<count { indices.append(p[i]) }
    default:
        break
    }
    if submesh.geometryType == .quads, indices.count >= 4 {
        var tris = [UInt32]()
        tris.reserveCapacity((indices.count / 4) * 6)
        var i = 0
        while i + 3 < indices.count {
            let a = indices[i], b = indices[i+1], c = indices[i+2], d = indices[i+3]
            tris.append(contentsOf: [a, b, c, a, c, d])
            i += 4
        }
        return tris
    }
    if submesh.geometryType == .triangles {
        return indices
    }
    return []
}

private func traverseMeshes(_ obj: MDLObject, parentTransform: simd_float4x4, out: inout [(MDLMesh, simd_float4x4)]) {
    let local: simd_float4x4
    if let t = obj.transform {
        local = t.matrix
    } else {
        local = matrix_identity_float4x4
    }
    let world = simd_mul(parentTransform, local)
    if let mesh = obj as? MDLMesh {
        out.append((mesh, world))
    }
    for child in obj.children.objects {
        traverseMeshes(child, parentTransform: world, out: &out)
    }
}

func convertUSDZToGLB(inputURL: URL, outputURL: URL) throws {
    let asset = MDLAsset(url: inputURL)
    asset.loadTextures()
    var collected = [(MDLMesh, simd_float4x4)]()
    for i in 0..<asset.count {
        traverseMeshes(asset.object(at: i), parentTransform: matrix_identity_float4x4, out: &collected)
    }
    if collected.isEmpty {
        throw NSError(domain: "USDZConverter", code: 1, userInfo: [NSLocalizedDescriptionKey: "No meshes found in USDZ"])
    }

    var bin = Data()
    var bufferViews = [[String: Any]]()
    var accessors = [[String: Any]]()
    var images = [[String: Any]]()
    var textures = [[String: Any]]()
    var materials = [[String: Any]]()
    var primitives = [[String: Any]]()
    var textureCache = [ObjectIdentifier: Int]()

    for (mesh, worldM) in collected {
        guard let rawPositions = extractVec3Attribute(mesh, name: MDLVertexAttributePosition), !rawPositions.isEmpty else {
            continue
        }
        var flatPos = [Float]()
        flatPos.reserveCapacity(rawPositions.count * 3)
        var pMin = SIMD3<Float>(repeating: Float.greatestFiniteMagnitude)
        var pMax = SIMD3<Float>(repeating: -Float.greatestFiniteMagnitude)
        for p in rawPositions {
            let wp4 = simd_mul(worldM, SIMD4<Float>(p.x, p.y, p.z, 1.0))
            let wp = SIMD3<Float>(wp4.x, wp4.y, wp4.z)
            flatPos.append(wp.x); flatPos.append(wp.y); flatPos.append(wp.z)
            pMin = simd_min(pMin, wp)
            pMax = simd_max(pMax, wp)
        }
        let posSlice = flatPos.withUnsafeBytes { appendBytes(&bin, $0) }
        let posBv = bufferViews.count
        bufferViews.append(["buffer": 0, "byteOffset": posSlice.offset, "byteLength": posSlice.length, "target": 34962])
        let posAcc = accessors.count
        accessors.append([
            "bufferView": posBv, "componentType": 5126, "count": rawPositions.count, "type": "VEC3",
            "min": [Double(pMin.x), Double(pMin.y), Double(pMin.z)],
            "max": [Double(pMax.x), Double(pMax.y), Double(pMax.z)],
        ])

        var uvAcc: Int? = nil
        if let uvs = extractVec2Attribute(mesh, name: MDLVertexAttributeTextureCoordinate), uvs.count == rawPositions.count {
            var flatUV = [Float]()
            flatUV.reserveCapacity(uvs.count * 2)
            for uv in uvs {
                flatUV.append(uv.x.isFinite ? uv.x : 0)
                flatUV.append(uv.y.isFinite ? uv.y : 0)
            }
            let uvSlice = flatUV.withUnsafeBytes { appendBytes(&bin, $0) }
            let uvBv = bufferViews.count
            bufferViews.append(["buffer": 0, "byteOffset": uvSlice.offset, "byteLength": uvSlice.length, "target": 34962])
            let acc = accessors.count
            accessors.append(["bufferView": uvBv, "componentType": 5126, "count": uvs.count, "type": "VEC2"])
            uvAcc = acc
        }

        for subAny in mesh.submeshes ?? [] {
            guard let sub = subAny as? MDLSubmesh else { continue }
            let indices = extractIndices(sub)
            guard !indices.isEmpty else { continue }
            let idxSlice = indices.withUnsafeBytes { appendBytes(&bin, $0) }
            let idxBv = bufferViews.count
            bufferViews.append(["buffer": 0, "byteOffset": idxSlice.offset, "byteLength": idxSlice.length, "target": 34963])
            let idxAcc = accessors.count
            accessors.append(["bufferView": idxBv, "componentType": 5125, "count": indices.count, "type": "SCALAR"])

            var pbr: [String: Any] = ["metallicFactor": 0.0, "roughnessFactor": 0.9]
            if let prop = sub.material?.property(with: .baseColor) {
                if prop.type == .texture,
                   let mdlTex = prop.textureSamplerValue?.texture {
                    let key = ObjectIdentifier(mdlTex)
                    let texIdx: Int
                    if let cached = textureCache[key] {
                        texIdx = cached
                    } else if let unmanaged = mdlTex.imageFromTexture() {
                        let cgImg = unmanaged.takeRetainedValue()
                        if let pngData = encodePNG(cgImg) {
                            let imgSlice = appendData(&bin, pngData)
                            let imgBv = bufferViews.count
                            bufferViews.append(["buffer": 0, "byteOffset": imgSlice.offset, "byteLength": imgSlice.length])
                            let imgIdx = images.count
                            images.append(["bufferView": imgBv, "mimeType": "image/png"])
                            texIdx = textures.count
                            textures.append(["sampler": 0, "source": imgIdx])
                            textureCache[key] = texIdx
                        } else {
                            texIdx = -1
                        }
                    } else {
                        texIdx = -1
                    }
                    if texIdx >= 0 && uvAcc != nil {
                        pbr["baseColorTexture"] = ["index": texIdx]
                        pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
                    } else {
                        pbr["baseColorFactor"] = [0.76, 0.76, 0.76, 1.0]
                    }
                } else if prop.type == .float3 {
                    let c = prop.float3Value
                    pbr["baseColorFactor"] = [Double(c.x), Double(c.y), Double(c.z), 1.0]
                } else if prop.type == .float4 {
                    let c = prop.float4Value
                    pbr["baseColorFactor"] = [Double(c.x), Double(c.y), Double(c.z), Double(c.w)]
                } else {
                    pbr["baseColorFactor"] = [0.76, 0.76, 0.76, 1.0]
                }
            } else {
                pbr["baseColorFactor"] = [0.76, 0.76, 0.76, 1.0]
            }

            let matIdx = materials.count
            materials.append(["doubleSided": true, "pbrMetallicRoughness": pbr])
            var attrs: [String: Any] = ["POSITION": posAcc]
            if let uvA = uvAcc, pbr["baseColorTexture"] != nil {
                attrs["TEXCOORD_0"] = uvA
            }
            primitives.append([
                "attributes": attrs,
                "indices": idxAcc,
                "material": matIdx,
                "mode": 4,
            ])
        }
    }

    if primitives.isEmpty {
        throw NSError(domain: "USDZConverter", code: 2, userInfo: [NSLocalizedDescriptionKey: "No triangular geometry in USDZ"])
    }

    let binPad = (-bin.count) & 3
    if binPad > 0 { bin.append(Data(count: binPad)) }

    var doc: [String: Any] = [
        "asset": ["version": "2.0", "generator": "ScanMerge3D-ModelIO"],
        "scene": 0,
        "scenes": [["nodes": [0]]],
        "nodes": [["mesh": 0]],
        "meshes": [["primitives": primitives]],
        "materials": materials,
        "buffers": [["byteLength": bin.count]],
        "bufferViews": bufferViews,
        "accessors": accessors,
    ]
    if !images.isEmpty {
        doc["images"] = images
        doc["samplers"] = [["magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497]]
        doc["textures"] = textures
    }

    var jsonData = try JSONSerialization.data(withJSONObject: doc, options: [.sortedKeys])
    let jsonPad = (-jsonData.count) & 3
    if jsonPad > 0 { jsonData.append(Data(repeating: 0x20, count: jsonPad)) }

    let totalLen = 12 + 8 + jsonData.count + 8 + bin.count
    var glb = Data()
    glb.reserveCapacity(totalLen)
    func appendLE32(_ v: UInt32) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { glb.append($0.bindMemory(to: UInt8.self)) }
    }
    appendLE32(0x46546C67)
    appendLE32(2)
    appendLE32(UInt32(totalLen))
    appendLE32(UInt32(jsonData.count))
    appendLE32(0x4E4F534A)
    glb.append(jsonData)
    appendLE32(UInt32(bin.count))
    appendLE32(0x004E4942)
    glb.append(bin)

    try glb.write(to: outputURL, options: .atomic)
}
