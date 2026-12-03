import ARKit
import CoreVideo
import Foundation
import simd

struct SurfaceCell: Hashable {
    let x,y,z: Int
}
struct FloorCell: Hashable {
    let x,z: Int
}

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

/// Sparse samples of actual high-confidence depth, in 25 cm session cells.
/// These are observed surface locations, not complete coverage or a mesh.
func observedSurfaceCells(_ frame: ARFrame) -> Set<SurfaceCell> {
    guard let depth = frame.sceneDepth, let confidence = depth.confidenceMap else { return [] }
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
    let fx = k[0][0], fy = k[1][1], cx = k[2][0], cy = k[2][1]
    guard fx>0,fy>0 else { return [] }
    var result: Set<SurfaceCell> = []
    for y in stride(from: 0, to: h, by: max(1,h/16)) {
        let dr = db.advanced(by: y*ds).assumingMemoryBound(to: Float.self)
        let cr = cb.advanced(by: y*cs).assumingMemoryBound(to: UInt8.self)
        for x in stride(from: 0, to: w, by: max(1,w/20)) {
            let z = dr[x]
            guard cr[x]==2, z.isFinite,z>=0.15,z<=5 else { continue }
            let u = (Float(x)+0.5)*Float(rw)/Float(w)-0.5
            let v = (Float(y)+0.5)*Float(rh)/Float(h)-0.5
            let p = T * SIMD4((u-cx)*z/fx,-(v-cy)*z/fy,-z,1)
            guard p.x.isFinite,p.y.isFinite,p.z.isFinite,
                  abs(p.x)<10000,abs(p.y)<10000,abs(p.z)<10000 else { continue }
            result.insert(SurfaceCell(x:Int(floor(p.x/0.25)),y:Int(floor(p.y/0.25)),z:Int(floor(p.z/0.25))))
        }
    }
    return result
}
