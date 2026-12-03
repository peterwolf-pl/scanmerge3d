// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ScanMergeObjectCapture",
    platforms: [.macOS(.v14)],
    products: [.executable(name: "scanmerge-objectcapture", targets: ["ScanMergeObjectCapture"])],
    targets: [.executableTarget(name: "ScanMergeObjectCapture")]
)
