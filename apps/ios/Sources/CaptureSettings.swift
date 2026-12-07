import Foundation

// MARK: - Profile & Sub-Configuration Types

struct CaptureProfile: Codable, Equatable, Identifiable {
    enum PresetKind: String, Codable, CaseIterable, Identifiable {
        case building, room, machine, detail, custom
        var id: String { rawValue }
        var displayName: String {
            switch self {
            case .building: return "Building"
            case .room: return "Room"
            case .machine: return "Machine"
            case .detail: return "Detail"
            case .custom: return "Custom"
            }
        }
        var summary: String {
            switch self {
            case .building:
                return "Configurable starting preset for large multi-room surveys (500 ms, 100 mm, 40 mm voxel)."
            case .room:
                return "Configurable starting preset for interior rooms (250 ms, 40 mm, 20 mm voxel)."
            case .machine:
                return "Configurable starting preset for industrial machinery (250 ms, 25 mm, 10 mm voxel)."
            case .detail:
                return "Configurable dense sampling preset (250 ms, 15 mm, 5 mm voxel). Does not claim sub-sensor LiDAR accuracy."
            case .custom:
                return "Operator-defined profile."
            }
        }
    }

    let id: UUID
    var name: String
    var preset: PresetKind
    var isBuiltIn: Bool
    var settings: CaptureSettings

    static func builtInProfiles() -> [CaptureProfile] {
        [
            makePreset(.building, id: UUID(uuidString: "00000000-0000-0000-0000-000000000001")!),
            makePreset(.room, id: UUID(uuidString: "00000000-0000-0000-0000-000000000002")!),
            makePreset(.machine, id: UUID(uuidString: "00000000-0000-0000-0000-000000000003")!),
            makePreset(.detail, id: UUID(uuidString: "00000000-0000-0000-0000-000000000004")!),
            makePreset(.custom, id: UUID(uuidString: "00000000-0000-0000-0000-000000000005")!),
        ]
    }

    static func makePreset(_ preset: PresetKind, id: UUID = UUID(), name: String? = nil) -> CaptureProfile {
        let profileName = name ?? preset.displayName
        let settings = CaptureSettings.preset(preset, profileID: id, profileName: profileName)
        return CaptureProfile(id: id, name: profileName, preset: preset, isBuiltIn: preset != .custom, settings: settings)
    }

    func duplicated(named newName: String) -> CaptureProfile {
        let newID = UUID()
        var copy = settings
        copy.profileID = newID
        copy.profileName = newName
        copy.preset = .custom
        return CaptureProfile(id: newID, name: newName, preset: .custom, isBuiltIn: false, settings: copy)
    }
}

struct ReconstructionProfile: Codable, Equatable {
    static let validAtlasSizes = [512, 1024, 2048, 4096]
    var voxelSizeMm: Double
    var textureAtlasSize: Int
    var frameStep: Int
    var detailAccuracyNotice: String?

    static func preset(_ kind: CaptureProfile.PresetKind) -> ReconstructionProfile {
        switch kind {
        case .building:
            return ReconstructionProfile(voxelSizeMm: 40, textureAtlasSize: 1024, frameStep: 3, detailAccuracyNotice: nil)
        case .room, .custom:
            return ReconstructionProfile(voxelSizeMm: 20, textureAtlasSize: 2048, frameStep: 1, detailAccuracyNotice: nil)
        case .machine:
            return ReconstructionProfile(voxelSizeMm: 10, textureAtlasSize: 2048, frameStep: 1, detailAccuracyNotice: nil)
        case .detail:
            return ReconstructionProfile(
                voxelSizeMm: 5, textureAtlasSize: 4096, frameStep: 1,
                detailAccuracyNotice: "LiDAR detail mode configures tighter sampling/voxel defaults; it does not claim sub-sensor accuracy."
            )
        }
    }
}

struct DevicePerformanceProfile: Codable, Equatable {
    enum Level: String, Codable, CaseIterable, Identifiable {
        case lowPower, balanced, highThroughput
        var id: String { rawValue }
        var displayName: String {
            switch self {
            case .lowPower: return "Low Power"
            case .balanced: return "Balanced"
            case .highThroughput: return "High Throughput"
            }
        }
    }

    var level: Level
    var previewOverlayIntervalSec: Double
    var uiPublishIntervalSec: Double
    var guidanceSampleIntervalSec: Double
    var thermalSlowdownMultiplier: Double

    static let `default` = DevicePerformanceProfile(
        level: .balanced,
        previewOverlayIntervalSec: 0.35,
        uiPublishIntervalSec: 0.25,
        guidanceSampleIntervalSec: 0.22,
        thermalSlowdownMultiplier: 2.0
    )

    static func forLevel(_ level: Level) -> DevicePerformanceProfile {
        switch level {
        case .lowPower:
            return DevicePerformanceProfile(
                level: .lowPower, previewOverlayIntervalSec: 0.60, uiPublishIntervalSec: 0.40,
                guidanceSampleIntervalSec: 0.35, thermalSlowdownMultiplier: 2.5
            )
        case .balanced:
            return .default
        case .highThroughput:
            return DevicePerformanceProfile(
                level: .highThroughput, previewOverlayIntervalSec: 0.25, uiPublishIntervalSec: 0.20,
                guidanceSampleIntervalSec: 0.18, thermalSlowdownMultiplier: 1.5
            )
        }
    }
}

struct AprilTagDetectionSettings: Codable, Equatable {
    enum DetectionQuality: String, Codable, CaseIterable, Identifiable {
        case energySaving, standard, highAccuracy, calibration
        var id: String { rawValue }
        var displayName: String {
            switch self {
            case .energySaving: return "Energy Saving (decimate 3.0)"
            case .standard: return "Standard (decimate 2.0)"
            case .highAccuracy: return "High Accuracy (decimate 1.5)"
            case .calibration: return "Calibration (decimate 1.0)"
            }
        }
        var quadDecimate: Float {
            switch self {
            case .energySaving: return 3.0
            case .standard: return 2.0
            case .highAccuracy: return 1.5
            case .calibration: return 1.0
            }
        }
    }

    var detectionQuality: DetectionQuality
    var detectionFrequencyHz: Double
    var minimumDecisionMargin: Double
    var maximumHammingDistance: Int
    var minimumObservationCount: Int
    var minimumCameraBaselineM: Double
    var expectedMarkerSizeM: Double?
    var automaticMarkerReadiness: Bool
    var adaptiveModeSwitching: Bool = true

    static let `default` = AprilTagDetectionSettings(
        detectionQuality: .standard,
        detectionFrequencyHz: 3.0,
        minimumDecisionMargin: 20.0,
        maximumHammingDistance: 0,
        minimumObservationCount: 3,
        minimumCameraBaselineM: 0.12,
        expectedMarkerSizeM: nil,
        automaticMarkerReadiness: true,
        adaptiveModeSwitching: true
    )

    init(detectionQuality: DetectionQuality,
         detectionFrequencyHz: Double,
         minimumDecisionMargin: Double,
         maximumHammingDistance: Int,
         minimumObservationCount: Int,
         minimumCameraBaselineM: Double,
         expectedMarkerSizeM: Double?,
         automaticMarkerReadiness: Bool,
         adaptiveModeSwitching: Bool = true) {
        self.detectionQuality = detectionQuality
        self.detectionFrequencyHz = detectionFrequencyHz
        self.minimumDecisionMargin = minimumDecisionMargin
        self.maximumHammingDistance = maximumHammingDistance
        self.minimumObservationCount = minimumObservationCount
        self.minimumCameraBaselineM = minimumCameraBaselineM
        self.expectedMarkerSizeM = expectedMarkerSizeM
        self.automaticMarkerReadiness = automaticMarkerReadiness
        self.adaptiveModeSwitching = adaptiveModeSwitching
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        detectionQuality = try c.decode(DetectionQuality.self, forKey: .detectionQuality)
        detectionFrequencyHz = try c.decode(Double.self, forKey: .detectionFrequencyHz)
        minimumDecisionMargin = try c.decode(Double.self, forKey: .minimumDecisionMargin)
        maximumHammingDistance = try c.decode(Int.self, forKey: .maximumHammingDistance)
        minimumObservationCount = try c.decode(Int.self, forKey: .minimumObservationCount)
        minimumCameraBaselineM = try c.decode(Double.self, forKey: .minimumCameraBaselineM)
        expectedMarkerSizeM = try c.decodeIfPresent(Double.self, forKey: .expectedMarkerSizeM)
        automaticMarkerReadiness = try c.decode(Bool.self, forKey: .automaticMarkerReadiness)
        adaptiveModeSwitching = try c.decodeIfPresent(Bool.self, forKey: .adaptiveModeSwitching) ?? true
    }
}

struct CameraCaptureSettings: Codable, Equatable {
    enum RGBRecordingQuality: String, Codable, CaseIterable, Identifiable {
        case standard, high, maximum
        var id: String { rawValue }
        var displayName: String {
            switch self {
            case .standard: return "Standard"
            case .high: return "High"
            case .maximum: return "Maximum"
            }
        }
    }

    var jpegCompressionQuality: Double
    var rgbRecordingQuality: RGBRecordingQuality
    var minimumImageSharpness: Double
    var minimumFrameIntervalMs: Double
    var translationThresholdMm: Double
    var rotationThresholdDeg: Double
    var maximumSpeedMps: Double
    var maximumAngularSpeedDegPerSec: Double
    var stationaryFrameIntervalSec: Double
    var maximumCaptureFrameRateHz: Double
    var exposureConsistencyDiagnostics: Bool
    var motionBlurRejection: Bool
    var highResolutionPhotoCapture: Bool

    static func preset(_ kind: CaptureProfile.PresetKind) -> CameraCaptureSettings {
        switch kind {
        case .building:
            return CameraCaptureSettings(
                jpegCompressionQuality: 0.94, rgbRecordingQuality: .high,
                minimumImageSharpness: 4.0, minimumFrameIntervalMs: 500,
                translationThresholdMm: 100, rotationThresholdDeg: 10,
                maximumSpeedMps: 0.60, maximumAngularSpeedDegPerSec: 45,
                stationaryFrameIntervalSec: 2.0, maximumCaptureFrameRateHz: 10,
                exposureConsistencyDiagnostics: true, motionBlurRejection: true,
                highResolutionPhotoCapture: false
            )
        case .room, .custom:
            return CameraCaptureSettings(
                jpegCompressionQuality: 0.98, rgbRecordingQuality: .high,
                minimumImageSharpness: 4.0, minimumFrameIntervalMs: 250,
                translationThresholdMm: 40, rotationThresholdDeg: 5,
                maximumSpeedMps: 0.35, maximumAngularSpeedDegPerSec: 30,
                stationaryFrameIntervalSec: 1.5, maximumCaptureFrameRateHz: 15,
                exposureConsistencyDiagnostics: true, motionBlurRejection: true,
                highResolutionPhotoCapture: false
            )
        case .machine:
            return CameraCaptureSettings(
                jpegCompressionQuality: 0.98, rgbRecordingQuality: .high,
                minimumImageSharpness: 5.0, minimumFrameIntervalMs: 250,
                translationThresholdMm: 25, rotationThresholdDeg: 3,
                maximumSpeedMps: 0.15, maximumAngularSpeedDegPerSec: 20,
                stationaryFrameIntervalSec: 1.0, maximumCaptureFrameRateHz: 15,
                exposureConsistencyDiagnostics: true, motionBlurRejection: true,
                highResolutionPhotoCapture: true
            )
        case .detail:
            return CameraCaptureSettings(
                jpegCompressionQuality: 0.98, rgbRecordingQuality: .maximum,
                minimumImageSharpness: 6.0, minimumFrameIntervalMs: 250,
                translationThresholdMm: 15, rotationThresholdDeg: 2,
                maximumSpeedMps: 0.10, maximumAngularSpeedDegPerSec: 15,
                stationaryFrameIntervalSec: 1.0, maximumCaptureFrameRateHz: 15,
                exposureConsistencyDiagnostics: true, motionBlurRejection: true,
                highResolutionPhotoCapture: true
            )
        }
    }
}

struct LiDARCaptureSettings: Codable, Equatable {
    var minimumConfidence: Int
    var minimumDepthM: Double
    var maximumDepthM: Double
    var recordRawDepth: Bool
    var recordSmoothedDepth: Bool
    var depthDiscontinuityRejection: Bool

    var recordsBothDepthVariants: Bool { recordRawDepth && recordSmoothedDepth }

    static let `default` = LiDARCaptureSettings(
        minimumConfidence: 2,
        minimumDepthM: 0.15,
        maximumDepthM: 5.0,
        recordRawDepth: true,
        recordSmoothedDepth: false,
        depthDiscontinuityRejection: true
    )
}

struct CaptureManagementSettings: Codable, Equatable {
    enum ThermalPolicy: String, Codable, CaseIterable, Identifiable {
        case strict, balanced, warnOnly
        var id: String { rawValue }
        var displayName: String {
            switch self {
            case .strict: return "Strict (stop on serious/critical)"
            case .balanced: return "Balanced (slowdown serious, stop critical)"
            case .warnOnly: return "Warn Only (stop on critical if safe termination enabled)"
            }
        }
    }

    var maximumSegmentDurationSec: Double
    var maximumFramesPerSegment: Int
    var independentSessionDurationLimitSec: Double?
    var minimumAvailableStorageMiB: Int
    var thermalManagementPolicy: ThermalPolicy
    var automaticRecordingSlowdown: Bool
    var safeRecordingTermination: Bool
    var captureQualityWarnings: Bool

    static let `default` = CaptureManagementSettings(
        maximumSegmentDurationSec: 120.0,
        maximumFramesPerSegment: 240,
        independentSessionDurationLimitSec: nil,
        minimumAvailableStorageMiB: 512,
        thermalManagementPolicy: .balanced,
        automaticRecordingSlowdown: true,
        safeRecordingTermination: true,
        captureQualityWarnings: true
    )
}

// MARK: - Top-level Versioned CaptureSettings

struct CaptureSettings: Codable, Equatable {
    static let currentSchemaVersion = 1

    enum ValidationError: LocalizedError, Equatable {
        case invalidSchemaVersion(Int)
        case invalidValue(parameter: String, detail: String)

        var errorDescription: String? {
            switch self {
            case .invalidSchemaVersion(let v): return "Unsupported capture settings schema version \(v)."
            case .invalidValue(let p, let d): return "\(p): \(d)"
            }
        }
    }

    struct ParameterDescriptor: Equatable, Identifiable {
        let id: String
        let section: String
        let title: String
        let unit: String
        let description: String
        let rangeDescription: String
        let defaultSummary: String
    }

    var schemaVersion: Int
    var profileID: UUID
    var profileName: String
    var preset: CaptureProfile.PresetKind
    var samplingMode: CapturePolicy.Mode
    var camera: CameraCaptureSettings
    var lidar: LiDARCaptureSettings
    var management: CaptureManagementSettings
    var reconstruction: ReconstructionProfile
    var performance: DevicePerformanceProfile
    var aprilTag: AprilTagDetectionSettings

    static func preset(_ kind: CaptureProfile.PresetKind,
                       profileID: UUID = UUID(uuidString: "00000000-0000-0000-0000-000000000002")!,
                       profileName: String? = nil) -> CaptureSettings {
        CaptureSettings(
            schemaVersion: currentSchemaVersion,
            profileID: profileID,
            profileName: profileName ?? kind.displayName,
            preset: kind,
            samplingMode: .adaptive,
            camera: .preset(kind),
            lidar: .default,
            management: .default,
            reconstruction: .preset(kind),
            performance: .default,
            aprilTag: .default
        )
    }

    static let `default` = preset(.room)

    func validate() throws {
        guard schemaVersion == Self.currentSchemaVersion else {
            throw ValidationError.invalidSchemaVersion(schemaVersion)
        }
        guard !profileName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError.invalidValue(parameter: "Profile name", detail: "must not be empty")
        }
        func checkRange(_ name: String, _ val: Double, _ minVal: Double, _ maxVal: Double) throws {
            guard val.isFinite, val >= minVal, val <= maxVal else {
                throw ValidationError.invalidValue(parameter: name, detail: "must be in [\(minVal), \(maxVal)]")
            }
        }
        try checkRange("JPEG compression quality", camera.jpegCompressionQuality, 0.50, 1.0)
        try checkRange("Minimum image sharpness", camera.minimumImageSharpness, 0.5, 100.0)
        try checkRange("Minimum frame interval (ms)", camera.minimumFrameIntervalMs, 50.0, 5000.0)
        try checkRange("Translation threshold (mm)", camera.translationThresholdMm, 5.0, 500.0)
        try checkRange("Rotation threshold (deg)", camera.rotationThresholdDeg, 0.5, 45.0)
        try checkRange("Maximum speed (m/s)", camera.maximumSpeedMps, 0.05, 2.5)
        try checkRange("Maximum angular speed (deg/s)", camera.maximumAngularSpeedDegPerSec, 5.0, 180.0)
        try checkRange("Stationary refresh (s)", camera.stationaryFrameIntervalSec, 0.25, 10.0)
        try checkRange("Maximum capture frame rate (Hz)", camera.maximumCaptureFrameRateHz, 1.0, 30.0)

        guard (0...2).contains(lidar.minimumConfidence) else {
            throw ValidationError.invalidValue(parameter: "Minimum LiDAR confidence", detail: "must be 0, 1, or 2")
        }
        try checkRange("Minimum depth (m)", lidar.minimumDepthM, 0.10, 2.0)
        try checkRange("Maximum depth (m)", lidar.maximumDepthM, 0.50, 8.0)
        guard lidar.minimumDepthM < lidar.maximumDepthM else {
            throw ValidationError.invalidValue(parameter: "LiDAR depth range", detail: "minimumDepthM must be < maximumDepthM")
        }
        guard lidar.recordRawDepth || lidar.recordSmoothedDepth else {
            throw ValidationError.invalidValue(parameter: "Depth variant", detail: "enable raw depth, smoothed depth, or both")
        }

        try checkRange("Maximum segment duration (s)", management.maximumSegmentDurationSec, 10.0, 600.0)
        guard (10...2000).contains(management.maximumFramesPerSegment) else {
            throw ValidationError.invalidValue(parameter: "Maximum frames per segment", detail: "must be in [10, 2000]")
        }
        if let limit = management.independentSessionDurationLimitSec {
            try checkRange("Independent session duration limit (s)", limit, 30.0, 3600.0)
        }
        guard (128...16384).contains(management.minimumAvailableStorageMiB) else {
            throw ValidationError.invalidValue(parameter: "Minimum available storage (MiB)", detail: "must be in [128, 16384]")
        }

        try checkRange("Reconstruction voxel (mm)", reconstruction.voxelSizeMm, 3.0, 100.0)
        guard ReconstructionProfile.validAtlasSizes.contains(reconstruction.textureAtlasSize) else {
            throw ValidationError.invalidValue(parameter: "Texture atlas size", detail: "must be 512, 1024, 2048, or 4096")
        }
        guard (1...10).contains(reconstruction.frameStep) else {
            throw ValidationError.invalidValue(parameter: "Reconstruction frame step", detail: "must be in [1, 10]")
        }

        try checkRange("Preview overlay interval (s)", performance.previewOverlayIntervalSec, 0.15, 2.0)
        try checkRange("UI publish interval (s)", performance.uiPublishIntervalSec, 0.10, 1.0)
        try checkRange("Guidance sample interval (s)", performance.guidanceSampleIntervalSec, 0.10, 2.0)
        try checkRange("Thermal slowdown multiplier", performance.thermalSlowdownMultiplier, 1.25, 4.0)

        try checkRange("AprilTag detection frequency (Hz)", aprilTag.detectionFrequencyHz, 0.5, 15.0)
        try checkRange("Minimum decision margin", aprilTag.minimumDecisionMargin, 0.0, 200.0)
        guard (0...2).contains(aprilTag.maximumHammingDistance) else {
            throw ValidationError.invalidValue(parameter: "Maximum Hamming distance", detail: "must be 0, 1, or 2")
        }
        guard (1...20).contains(aprilTag.minimumObservationCount) else {
            throw ValidationError.invalidValue(parameter: "Minimum observation count", detail: "must be in [1, 20]")
        }
        try checkRange("Minimum camera baseline (m)", aprilTag.minimumCameraBaselineM, 0.02, 2.0)
        if let size = aprilTag.expectedMarkerSizeM {
            try checkRange("Expected marker size (m)", size, 0.02, 2.0)
        }
    }

    /// Rough conservative storage estimate per committed frame in bytes, used strictly
    /// to estimate remaining recording time above `minimumAvailableStorageMiB`.
    var estimatedBytesPerFrame: Int64 {
        let baseRGB: Int64
        switch camera.rgbRecordingQuality {
        case .standard: baseRGB = 320 * 1024
        case .high: baseRGB = 650 * 1024
        case .maximum: baseRGB = 1_200 * 1024
        }
        let jpegScale = 0.5 + 0.5 * camera.jpegCompressionQuality
        let rgbBytes = Int64(Double(baseRGB) * jpegScale)
        // Typical 256x192 float32 depth (196 KiB) + uint8 confidence (49 KiB) per variant.
        let depthVariantBytes: Int64 = 250 * 1024
        let variants = (lidar.recordRawDepth ? 1 : 0) + (lidar.recordSmoothedDepth ? 1 : 0)
        return max(64 * 1024, rgbBytes + Int64(variants) * depthVariantBytes + 16 * 1024)
    }

    func estimatedRemainingRecordingSeconds(availableBytes: Int64, observedBytesPerFrame: Double? = nil) -> Double {
        let reserve = Int64(management.minimumAvailableStorageMiB) * 1024 * 1024
        let usable = max(0, availableBytes - reserve)
        let bytesPerFrame = max(Double(64 * 1024), observedBytesPerFrame ?? Double(estimatedBytesPerFrame))
        let effectiveHz = min(camera.maximumCaptureFrameRateHz, 1000.0 / max(50.0, camera.minimumFrameIntervalMs))
        let bytesPerSec = bytesPerFrame * max(0.25, effectiveHz * 0.5)
        return Double(usable) / max(1.0, bytesPerSec)
    }

    static let parameterCatalog: [ParameterDescriptor] = [
        ParameterDescriptor(
            id: "camera.minimumFrameIntervalMs", section: "Camera",
            title: "Minimum frame interval", unit: "ms",
            description: "Minimum elapsed time between committed adaptive keyframes.",
            rangeDescription: "50–5000 ms", defaultSummary: "Building 500, Room/Machine/Detail 250"
        ),
        ParameterDescriptor(
            id: "camera.translationThresholdMm", section: "Camera",
            title: "Translation threshold", unit: "mm",
            description: "Minimum camera motion before triggering an adaptive keyframe.",
            rangeDescription: "5–500 mm", defaultSummary: "Building 100, Room 40, Machine 25, Detail 15"
        ),
        ParameterDescriptor(
            id: "camera.rotationThresholdDeg", section: "Camera",
            title: "Rotation threshold", unit: "deg",
            description: "Minimum camera rotation before triggering an adaptive keyframe.",
            rangeDescription: "0.5–45 deg", defaultSummary: "Building 10, Room 5, Machine 3, Detail 2"
        ),
        ParameterDescriptor(
            id: "camera.maximumSpeedMps", section: "Camera",
            title: "Maximum speed", unit: "m/s",
            description: "Motion-speed cap above which keyframes are held until movement slows.",
            rangeDescription: "0.05–2.5 m/s", defaultSummary: "Building 0.60, Room 0.35, Machine 0.15, Detail 0.10"
        ),
        ParameterDescriptor(
            id: "camera.maximumAngularSpeedDegPerSec", section: "Camera",
            title: "Maximum angular speed", unit: "deg/s",
            description: "Angular velocity cap above which keyframes are held to limit blur.",
            rangeDescription: "5–180 deg/s", defaultSummary: "Building 45, Room 30, Machine 20, Detail 15"
        ),
        ParameterDescriptor(
            id: "camera.stationaryFrameIntervalSec", section: "Camera",
            title: "Stationary refresh", unit: "s",
            description: "Maximum interval before capturing a refresh keyframe while stationary.",
            rangeDescription: "0.25–10.0 s", defaultSummary: "Building 2.0, Room 1.5, Machine/Detail 1.0"
        ),
        ParameterDescriptor(
            id: "camera.jpegCompressionQuality", section: "Camera",
            title: "JPEG compression quality", unit: "0.50–1.00",
            description: "Immutable source JPEG encoding quality for committed frames.",
            rangeDescription: "0.50–1.00", defaultSummary: "0.98 (Building 0.94)"
        ),
        ParameterDescriptor(
            id: "camera.minimumImageSharpness", section: "Camera",
            title: "Minimum image sharpness", unit: "Laplacian var",
            description: "Luma detail heuristic floor for adaptive motion-blur rejection.",
            rangeDescription: "0.5–100.0", defaultSummary: "4.0 (Machine 5.0, Detail 6.0)"
        ),
        ParameterDescriptor(
            id: "camera.maximumCaptureFrameRateHz", section: "Camera",
            title: "Maximum capture frame rate", unit: "Hz",
            description: "Upper frequency cap for committed frames.",
            rangeDescription: "1–30 Hz", defaultSummary: "15 Hz (Building 10 Hz)"
        ),
        ParameterDescriptor(
            id: "lidar.minimumConfidence", section: "LiDAR",
            title: "Minimum confidence", unit: "0..2",
            description: "ARKit LiDAR confidence floor for derived guidance/preview filtering.",
            rangeDescription: "0, 1, or 2", defaultSummary: "2"
        ),
        ParameterDescriptor(
            id: "lidar.depthRange", section: "LiDAR",
            title: "Depth range", unit: "m",
            description: "Min/max metric depth bounds for live derived guidance/preview samples (raw saved rasters stay unmodified).",
            rangeDescription: "0.10–2.0 m min, 0.50–8.0 m max", defaultSummary: "0.15–5.0 m"
        ),
        ParameterDescriptor(
            id: "management.maximumSegmentDurationSec", section: "Capture Management",
            title: "Maximum segment duration", unit: "s",
            description: "Storage rollover duration per segment directory; does not reset ARKit tracking.",
            rangeDescription: "10–600 s", defaultSummary: "120 s"
        ),
        ParameterDescriptor(
            id: "management.maximumFramesPerSegment", section: "Capture Management",
            title: "Maximum frames per segment", unit: "frames",
            description: "Storage rollover frame count per segment directory; does not reset ARKit tracking.",
            rangeDescription: "10–2000 frames", defaultSummary: "240"
        ),
        ParameterDescriptor(
            id: "management.independentSessionDurationLimitSec", section: "Capture Management",
            title: "Session duration limit", unit: "s",
            description: "Optional auto-stop timer for an independent ARKit tracking session.",
            rangeDescription: "Off or 30–3600 s", defaultSummary: "Off"
        ),
        ParameterDescriptor(
            id: "management.minimumAvailableStorageMiB", section: "Capture Management",
            title: "Minimum available storage", unit: "MiB",
            description: "Free-space safety threshold triggering safe recording termination.",
            rangeDescription: "128–16384 MiB", defaultSummary: "512 MiB"
        ),
        ParameterDescriptor(
            id: "reconstruction.voxelSizeMm", section: "Reconstruction",
            title: "Reconstruction voxel", unit: "mm",
            description: "Starting TSDF voxel size hint recorded in the capture manifest (not measured accuracy).",
            rangeDescription: "3–100 mm", defaultSummary: "Building 40, Room 20, Machine 10, Detail 5"
        ),
        ParameterDescriptor(
            id: "reconstruction.textureAtlasSize", section: "Reconstruction",
            title: "Texture atlas", unit: "px",
            description: "Starting UV atlas edge dimension recorded in the capture manifest.",
            rangeDescription: "512, 1024, 2048, 4096", defaultSummary: "Building 1024, Room/Machine 2048, Detail 4096"
        ),
        ParameterDescriptor(
            id: "aprilTag.minimumDecisionMargin", section: "AprilTag",
            title: "Minimum decision margin", unit: "margin",
            description: "Minimum AprilTag 36h11 decision margin required to accept a detection.",
            rangeDescription: "0–200", defaultSummary: "20.0"
        ),
        ParameterDescriptor(
            id: "aprilTag.maximumHammingDistance", section: "AprilTag",
            title: "Maximum Hamming distance", unit: "bits",
            description: "Maximum allowed bit-error distance for AprilTag 36h11 decoding.",
            rangeDescription: "0–2 bits", defaultSummary: "0"
        ),
        ParameterDescriptor(
            id: "aprilTag.minimumObservationCount", section: "AprilTag",
            title: "Minimum observation count", unit: "frames",
            description: "Minimum saved frames observing a marker for baseline readiness.",
            rangeDescription: "1–20 frames", defaultSummary: "3"
        ),
        ParameterDescriptor(
            id: "aprilTag.minimumCameraBaselineM", section: "AprilTag",
            title: "Minimum camera baseline", unit: "m",
            description: "Minimum camera-center separation across marker observations for readiness.",
            rangeDescription: "0.02–2.0 m", defaultSummary: "0.12 m"
        ),
    ]
}

// MARK: - Native Persistence & Profile Store

final class CaptureProfileStore {
    private struct PersistedState: Codable {
        var schemaVersion: Int = CaptureSettings.currentSchemaVersion
        var activeProfileID: UUID
        var profiles: [CaptureProfile]
    }

    private let defaults: UserDefaults
    private let storageKey: String
    private let fileURL: URL?

    private(set) var profiles: [CaptureProfile]
    private(set) var activeProfileID: UUID

    var activeProfile: CaptureProfile {
        profiles.first { $0.id == activeProfileID } ?? profiles[1]
    }

    var activeSettings: CaptureSettings {
        activeProfile.settings
    }

    init(userDefaults: UserDefaults = .standard,
         storageKey: String = "scanmerge.capture.profiles.v1",
         fileURL: URL? = nil) {
        self.defaults = userDefaults
        self.storageKey = storageKey
        self.fileURL = fileURL ?? Self.defaultFileURL()
        let builtIns = CaptureProfile.builtInProfiles()
        self.profiles = builtIns
        self.activeProfileID = builtIns[1].id // Room default
        load()
    }

    private static func defaultFileURL() -> URL? {
        guard let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else {
            return nil
        }
        return support.appendingPathComponent("ScanMergeCapture", isDirectory: true)
            .appendingPathComponent("capture_profiles_v1.json")
    }

    private func load() {
        let data: Data?
        if let fileURL, let fileData = try? Data(contentsOf: fileURL) {
            data = fileData
        } else {
            data = defaults.data(forKey: storageKey)
        }
        guard let data,
              let decoded = try? JSONDecoder().decode(PersistedState.self, from: data),
              decoded.schemaVersion == CaptureSettings.currentSchemaVersion,
              !decoded.profiles.isEmpty else {
            return
        }
        var validProfiles: [CaptureProfile] = []
        for p in decoded.profiles where (try? p.settings.validate()) != nil {
            validProfiles.append(p)
        }
        // Ensure all built-in presets exist even after upgrades.
        for builtIn in CaptureProfile.builtInProfiles() where !validProfiles.contains(where: { $0.id == builtIn.id }) {
            validProfiles.append(builtIn)
        }
        profiles = validProfiles
        if profiles.contains(where: { $0.id == decoded.activeProfileID }) {
            activeProfileID = decoded.activeProfileID
        }
    }

    private func save() {
        let state = PersistedState(activeProfileID: activeProfileID, profiles: profiles)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(state) else { return }
        defaults.set(data, forKey: storageKey)
        if let fileURL {
            try? FileManager.default.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? data.write(to: fileURL, options: .atomic)
        }
    }

    func selectProfile(id: UUID) {
        guard profiles.contains(where: { $0.id == id }) else { return }
        activeProfileID = id
        save()
    }

    func updateActiveSettings(_ updated: CaptureSettings) throws {
        var copy = updated
        copy.profileID = activeProfile.id
        copy.profileName = activeProfile.name
        copy.preset = activeProfile.preset
        try copy.validate()
        guard let idx = profiles.firstIndex(where: { $0.id == activeProfile.id }) else { return }
        profiles[idx].settings = copy
        save()
    }

    @discardableResult
    func duplicateProfile(id: UUID, named rawName: String) throws -> CaptureProfile {
        let name = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else {
            throw CaptureSettings.ValidationError.invalidValue(parameter: "Profile name", detail: "must not be empty")
        }
        guard let source = profiles.first(where: { $0.id == id }) else {
            throw CaptureSettings.ValidationError.invalidValue(parameter: "Profile", detail: "source profile not found")
        }
        let copy = source.duplicated(named: name)
        try copy.settings.validate()
        profiles.append(copy)
        activeProfileID = copy.id
        save()
        return copy
    }

    func renameProfile(id: UUID, to rawName: String) throws {
        let name = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else {
            throw CaptureSettings.ValidationError.invalidValue(parameter: "Profile name", detail: "must not be empty")
        }
        guard let idx = profiles.firstIndex(where: { $0.id == id }) else { return }
        guard !profiles[idx].isBuiltIn else {
            throw CaptureSettings.ValidationError.invalidValue(parameter: "Profile", detail: "built-in preset names are fixed; duplicate to customize")
        }
        profiles[idx].name = name
        profiles[idx].settings.profileName = name
        save()
    }

    func deleteProfile(id: UUID) throws {
        guard let idx = profiles.firstIndex(where: { $0.id == id }) else { return }
        guard !profiles[idx].isBuiltIn else {
            throw CaptureSettings.ValidationError.invalidValue(parameter: "Profile", detail: "built-in profiles cannot be deleted")
        }
        profiles.remove(at: idx)
        if activeProfileID == id {
            activeProfileID = profiles.first(where: { $0.preset == .room })?.id ?? profiles[0].id
        }
        save()
    }

    func resetProfileToDefault(id: UUID) {
        guard let idx = profiles.firstIndex(where: { $0.id == id }) else { return }
        let p = profiles[idx]
        profiles[idx].settings = CaptureSettings.preset(p.preset, profileID: p.id, profileName: p.name)
        save()
    }

    func resetAllToDefaults() {
        let builtIns = CaptureProfile.builtInProfiles()
        profiles = builtIns
        activeProfileID = builtIns[1].id
        save()
    }

    func exportProfileData(id: UUID) throws -> Data {
        guard let profile = profiles.first(where: { $0.id == id }) else {
            throw CaptureSettings.ValidationError.invalidValue(parameter: "Profile", detail: "not found")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(profile)
    }

    @discardableResult
    func importProfile(from data: Data) throws -> CaptureProfile {
        var imported = try JSONDecoder().decode(CaptureProfile.self, from: data)
        try imported.settings.validate()
        let freshID = UUID()
        let cleanName = imported.name.trimmingCharacters(in: .whitespacesAndNewlines)
        let finalName = cleanName.isEmpty ? "Imported Custom" : cleanName
        imported = CaptureProfile(
            id: freshID,
            name: finalName,
            preset: .custom,
            isBuiltIn: false,
            settings: {
                var s = imported.settings
                s.profileID = freshID
                s.profileName = finalName
                s.preset = .custom
                return s
            }()
        )
        profiles.append(imported)
        activeProfileID = imported.id
        save()
        return imported
    }
}
