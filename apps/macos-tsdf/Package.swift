// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ScanMergeMetalTSDF",
    platforms: [.macOS(.v14)],
    products: [.executable(name: "scanmerge-metal-tsdf", targets: ["ScanMergeMetalTSDF"])],
    targets: [.executableTarget(name: "ScanMergeMetalTSDF")]
)
