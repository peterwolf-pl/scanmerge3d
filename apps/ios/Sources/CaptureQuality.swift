import ARKit
import CoreVideo
import Foundation
import simd

func poseDistance(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
    simd_distance(SIMD3(a.columns.3.x,a.columns.3.y,a.columns.3.z),
                  SIMD3(b.columns.3.x,b.columns.3.y,b.columns.3.z))
}
func poseAngle(_ a: simd_float4x4, _ b: simd_float4x4) -> Double {
    let q1 = simd_quatf(a), q2 = simd_quatf(b)
    let dot = min(1.0, max(0.0, abs(Double(simd_dot(q1.vector,q2.vector)))))
    return 2 * acos(dot) * 180 / .pi
}

func imageSharpness(_ image: CVPixelBuffer) throws -> Double {
    guard CVPixelBufferIsPlanar(image), CVPixelBufferGetPlaneCount(image) >= 1,
          CVPixelBufferLockBaseAddress(image, .readOnly) == kCVReturnSuccess else {
        throw TagError.pixelFormat
    }
    defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddressOfPlane(image, 0) else { throw TagError.pixelFormat }
    return lumaSharpness(base.assumingMemoryBound(to: UInt8.self),
        width: CVPixelBufferGetWidthOfPlane(image, 0),
        height: CVPixelBufferGetHeightOfPlane(image, 0),
        stride: CVPixelBufferGetBytesPerRowOfPlane(image, 0))
}

/// Sparse samples of actual depth, in 10 cm session cells, for derived live guidance.
/// These are observed surface locations, not complete coverage or a mesh; raw saved rasters stay unmodified.
func observedSurfaceSamples(_ frame: ARFrame, settings: LiDARCaptureSettings = .default) -> [SurfaceCell: SIMD3<Float>] {
    var result: [SurfaceCell: SIMD3<Float>] = [:]
    for item in observedSurfaceSampleDetails(frame, settings: settings) {
        result[item.cell] = item.point
    }
    return result
}

func observedSurfaceSampleDetails(_ frame: ARFrame, settings: LiDARCaptureSettings = .default) -> [SurfaceSampleDetail] {
    let depthData = settings.recordRawDepth ? (frame.sceneDepth ?? frame.smoothedSceneDepth) : (frame.smoothedSceneDepth ?? frame.sceneDepth)
    guard let depth = depthData, let confidence = depth.confidenceMap else { return [] }
    let d = depth.depthMap
    guard CVPixelBufferGetPixelFormatType(d) == kCVPixelFormatType_DepthFloat32,
          CVPixelBufferGetPixelFormatType(confidence) == kCVPixelFormatType_OneComponent8,
          CVPixelBufferLockBaseAddress(d, .readOnly) == kCVReturnSuccess else { return [] }
    defer { CVPixelBufferUnlockBaseAddress(d, .readOnly) }
    guard CVPixelBufferLockBaseAddress(confidence, .readOnly) == kCVReturnSuccess else { return [] }
    defer { CVPixelBufferUnlockBaseAddress(confidence, .readOnly) }
    let w = CVPixelBufferGetWidth(d), h = CVPixelBufferGetHeight(d)
    guard w>0,h>0, CVPixelBufferGetWidth(confidence)==w, CVPixelBufferGetHeight(confidence)==h,
          let db = CVPixelBufferGetBaseAddress(d), let cb = CVPixelBufferGetBaseAddress(confidence) else { return [] }
    let ds = CVPixelBufferGetBytesPerRow(d), cs = CVPixelBufferGetBytesPerRow(confidence)
    let rw = CVPixelBufferGetWidth(frame.capturedImage), rh = CVPixelBufferGetHeight(frame.capturedImage)
    let k = frame.camera.intrinsics, T = frame.camera.transform
    let camPos = SIMD3<Float>(T.columns.3.x, T.columns.3.y, T.columns.3.z)
    let fx = k[0][0], fy = k[1][1], cx = k[2][0], cy = k[2][1]
    guard fx>0,fy>0 else { return [] }
    let minConf = UInt8(max(0, min(2, settings.minimumConfidence)))
    let minZ = Float(settings.minimumDepthM)
    let maxZ = Float(settings.maximumDepthM)
    let rejectDiscontinuity = settings.depthDiscontinuityRejection
    var seen: Set<SurfaceCell> = []
    var result: [SurfaceSampleDetail] = []
    // Round up the strides to bound each committed frame to 40 × 32 sample sites.
    let xStep = (w + 39) / 40, yStep = (h + 31) / 32
    for y in stride(from: 0, to: h, by: yStep) {
        let dr = db.advanced(by: y*ds).assumingMemoryBound(to: Float.self)
        let cr = cb.advanced(by: y*cs).assumingMemoryBound(to: UInt8.self)
        for x in stride(from: 0, to: w, by: xStep) {
            let z = dr[x]
            guard cr[x] >= minConf, cr[x] <= 2, z.isFinite, z >= minZ, z <= maxZ else { continue }
            if rejectDiscontinuity && x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                let dUp = db.advanced(by: (y - 1) * ds).assumingMemoryBound(to: Float.self)[x]
                let dDn = db.advanced(by: (y + 1) * ds).assumingMemoryBound(to: Float.self)[x]
                let dLf = dr[x - 1], dRt = dr[x + 1]
                let jump = max(max(abs(z - dUp), abs(z - dDn)), max(abs(z - dLf), abs(z - dRt)))
                if !jump.isFinite || jump > max(0.06, 0.04 * z) { continue }
            }
            let u = (Float(x)+0.5)*Float(rw)/Float(w)-0.5
            let v = (Float(y)+0.5)*Float(rh)/Float(h)-0.5
            // Same right-handed Y-up ARKit session frame as the live preview.
            let world = T * SIMD4((u-cx)*z/fx,-(v-cy)*z/fy,-z,1)
            let p = SIMD3(world.x, world.y, world.z)
            guard p.x.isFinite,p.y.isFinite,p.z.isFinite,
                  abs(p.x)<10000,abs(p.y)<10000,abs(p.z)<10000 else { continue }
            let cell = SurfaceCell(sample: p)
            if seen.insert(cell).inserted {
                result.append(SurfaceSampleDetail(
                    cell: cell,
                    point: p,
                    confidence: cr[x],
                    cameraDistanceM: simd_distance(camPos, p)
                ))
            }
        }
    }
    return result
}

/// Samples a clean 3D session point from ARKit depth near a normalized image coordinate (0..1, 0..1).
func sampleLiDARPoint(in frame: ARFrame, normalizedPoint: CGPoint = CGPoint(x: 0.5, y: 0.5)) -> SIMD3<Double>? {
    guard let depth = frame.sceneDepth else { return nil }
    let d = depth.depthMap
    guard CVPixelBufferGetPixelFormatType(d) == kCVPixelFormatType_DepthFloat32,
          CVPixelBufferLockBaseAddress(d, .readOnly) == kCVReturnSuccess else { return nil }
    defer { CVPixelBufferUnlockBaseAddress(d, .readOnly) }
    let w = CVPixelBufferGetWidth(d), h = CVPixelBufferGetHeight(d)
    guard w > 0, h > 0, let db = CVPixelBufferGetBaseAddress(d) else { return nil }
    let ds = CVPixelBufferGetBytesPerRow(d)
    let rw = CVPixelBufferGetWidth(frame.capturedImage), rh = CVPixelBufferGetHeight(frame.capturedImage)
    let k = frame.camera.intrinsics, T = frame.camera.transform
    let fx = Double(k[0][0]), fy = Double(k[1][1]), cx = Double(k[2][0]), cy = Double(k[2][1])
    guard fx > 0, fy > 0 else { return nil }

    let centerX = min(max(Int(round(normalizedPoint.x * Double(w - 1))), 0), w - 1)
    let centerY = min(max(Int(round(normalizedPoint.y * Double(h - 1))), 0), h - 1)

    var depths: [(Int, Int, Double)] = []
    for dy in -2...2 {
        for dx in -2...2 {
            let x = centerX + dx, y = centerY + dy
            guard x >= 0, x < w, y >= 0, y < h else { continue }
            let z = Double(db.advanced(by: y * ds).assumingMemoryBound(to: Float.self)[x])
            if z.isFinite && z >= 0.15 && z <= 6.0 {
                depths.append((x, y, z))
            }
        }
    }
    guard !depths.isEmpty else { return nil }
    depths.sort { $0.2 < $1.2 }
    let med = depths[depths.count / 2]
    let u = (Double(med.0) + 0.5) * Double(rw) / Double(w) - 0.5
    let v = (Double(med.1) + 0.5) * Double(rh) / Double(h) - 0.5
    let z = med.2
    let local = SIMD4<Float>(Float((u - cx) * z / fx), Float(-(v - cy) * z / fy), Float(-z), 1)
    let world = T * local
    return SIMD3<Double>(Double(world.x), Double(world.y), Double(world.z))
}

func sampleHighConfidenceWorldPoints(in frame: ARFrame, maxPoints: Int = 500) -> [SIMD3<Double>] {
    observedSurfaceSamples(frame).values.prefix(maxPoints).map { SIMD3<Double>($0) }
}
