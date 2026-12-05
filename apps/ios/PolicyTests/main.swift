import Foundation
let p = CapturePolicy()
func d(_ elapsed: Double, _ move: Double, _ rot: Double, _ speed: Double = 0, _ angular: Double = 0, _ first: Bool = false) -> Bool {
    p.decide(elapsed: elapsed, translation: move, rotation: rot, speed: speed, angularSpeed: angular, first: first).capture
}
precondition(d(0,0,0,0,0,true))
precondition(!d(2,1,0,1,0))
precondition(!d(2,0,90,0,90))
precondition(!d(0.1,1,10))
precondition(!d(0.5,0.01,1))
precondition(d(0.5,0.05,0))
precondition(d(0.5,0,6))
precondition(d(1.5,0,0))
precondition(!p.accepts(sharpness: 0))
precondition(p.accepts(sharpness: 5.0))
precondition(p.accepts(sharpness: 3.0, tagsDetected: 1))
precondition(!p.accepts(sharpness: 3.0, tagsDetected: 0))
var timed = p; timed.mode = .timed
precondition(timed.accepts(sharpness: 0))
precondition(timed.decide(elapsed: 0.5, translation: 0, rotation: 0, speed: 10, angularSpeed: 100, first: false).capture)
let flat = [UInt8](repeating: 100, count: 64*64)
let edges = (0..<64*64).map { UInt8(($0 % 64) % 4 < 2 ? 0 : 255) }
let a = flat.withUnsafeBufferPointer { lumaSharpness($0.baseAddress!, width:64,height:64,stride:64) }
let b = edges.withUnsafeBufferPointer { lumaSharpness($0.baseAddress!, width:64,height:64,stride:64) }
precondition(a == 0 && b > 12)
print("12 policy and sharpness checks passed; scores \(a), \(b)")
