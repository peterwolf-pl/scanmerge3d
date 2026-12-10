import Foundation

/// Phase 4.3 pre-completion audit report built from live session evidence before closing `.scanmerge`.
struct CaptureCompletionReport: Equatable {
    struct MissingRegionSummary: Equatable, Identifiable {
        let targetKey: String
        let missingPatchCount: Int
        var id: String { targetKey }
    }

    let observedRegionsCount: Int
    let wellObservedRegionsCount: Int
    let observedCoverageSummaryText: String
    let expectedCoveragePct: Int?
    let expectedTotalPatches: Int
    let expectedMissingPatches: Int
    let readyMarkersCount: Int
    let readyMarkerIDs: [Int]
    let weakMarkerIDs: [Int]
    let estimatedOverlapPct: Int
    let trackingInterruptionsCount: Int
    let lastTrackingInterruption: String?
    let missingSurfaceRegions: [MissingRegionSummary]
    let sessionStorageBytes: Int64
    let availableStorageBytes: Int64?
    let savedFramesCount: Int
    let skippedFramesCount: Int
    let meanImageSharpness: Double?
    let meanDepthConfidence: Double
    let warnings: [String]
    let qualitySummaryText: String

    var sessionStorageMiB: Double {
        Double(sessionStorageBytes) / (1024.0 * 1024.0)
    }

    var availableStorageMiB: Int64? {
        availableStorageBytes.map { $0 / (1024 * 1024) }
    }

    var hasRecommendedGaps: Bool {
        expectedMissingPatches > 0 || !weakMarkerIDs.isEmpty || trackingInterruptionsCount > 0 || savedFramesCount < 3
    }
}

enum CaptureCompletionSummaryBuilder {
    static func build(
        spatialStats: SpatialCoverageStats,
        roomCoverage: RoomCoverageSummary?,
        tagStatuses: [Int: TagReadinessTracker.MarkerStatus],
        trackingInterruptionsCount: Int,
        lastTrackingInterruption: String?,
        sessionStorageBytes: Int64,
        availableStorageBytes: Int64?,
        savedFramesCount: Int,
        skippedFramesCount: Int,
        warnings: [String],
        activeTagProfileName: String
    ) -> CaptureCompletionReport {
        let readyIDs = tagStatuses
            .filter { $0.value == .readyForRegistration || $0.value == .validated }
            .map(\.key)
            .sorted()
        let weakIDs = tagStatuses
            .filter {
                $0.value == .detected ||
                $0.value == .insufficientObservations ||
                $0.value == .weakGeometry ||
                $0.value == .rejected
            }
            .map(\.key)
            .sorted()

        let expectedPct = roomCoverage.map(\.greenPct)
        let expectedTotal = roomCoverage?.totalCount ?? 0
        let expectedMissing = roomCoverage?.redCount ?? 0

        let missingRegions: [CaptureCompletionReport.MissingRegionSummary]
        if let rc = roomCoverage, !rc.missingByTarget.isEmpty {
            missingRegions = rc.missingByTarget
                .filter { $0.value > 0 }
                .sorted { $0.value > $1.value }
                .prefix(8)
                .map { CaptureCompletionReport.MissingRegionSummary(targetKey: $0.key, missingPatchCount: $0.value) }
        } else if spatialStats.yellowCount > 0 {
            missingRegions = [
                CaptureCompletionReport.MissingRegionSummary(
                    targetKey: "Single-angle observed regions",
                    missingPatchCount: spatialStats.yellowCount
                )
            ]
        } else {
            missingRegions = []
        }

        // Estimated multi-view overlap from verified multi-angle regions (or expected green/yellow overlap when room geometry exists).
        let overlapPct: Int
        if let rc = roomCoverage, rc.totalCount > 0 {
            overlapPct = rc.greenPct
        } else {
            overlapPct = Int(round(spatialStats.multiViewOverlapRatio * 100.0))
        }

        let obsConf = roomCoverage != nil && roomCoverage!.meanConfidence > 0
            ? roomCoverage!.meanConfidence
            : spatialStats.meanConfidence
        let obsAngle = roomCoverage != nil && roomCoverage!.meanViewingAngleDiversityDeg > 0
            ? roomCoverage!.meanViewingAngleDiversityDeg
            : spatialStats.meanViewingAngleDiversityDeg
        let obsSharp = roomCoverage != nil && roomCoverage!.meanSharpness > 0
            ? roomCoverage!.meanSharpness
            : spatialStats.meanSharpness
        let obsText = String(
            format: "%d regions (%d multi-view, conf %.1f/2, avg parallax %.0f°)",
            spatialStats.observedCount,
            spatialStats.greenCount,
            obsConf,
            obsAngle
        )

        var summaryParts: [String] = []
        summaryParts.append("\(savedFramesCount) saved (\(skippedFramesCount) skipped)")
        if obsSharp > 0 {
            summaryParts.append(String(format: "mean sharpness %.1f", obsSharp))
        }
        summaryParts.append("tag profile: \(activeTagProfileName)")
        if !warnings.isEmpty {
            summaryParts.append(warnings.joined(separator: "; "))
        }

        return CaptureCompletionReport(
            observedRegionsCount: spatialStats.observedCount,
            wellObservedRegionsCount: spatialStats.greenCount,
            observedCoverageSummaryText: obsText,
            expectedCoveragePct: expectedPct,
            expectedTotalPatches: expectedTotal,
            expectedMissingPatches: expectedMissing,
            readyMarkersCount: readyIDs.count,
            readyMarkerIDs: readyIDs,
            weakMarkerIDs: weakIDs,
            estimatedOverlapPct: overlapPct,
            trackingInterruptionsCount: trackingInterruptionsCount,
            lastTrackingInterruption: lastTrackingInterruption,
            missingSurfaceRegions: missingRegions,
            sessionStorageBytes: sessionStorageBytes,
            availableStorageBytes: availableStorageBytes,
            savedFramesCount: savedFramesCount,
            skippedFramesCount: skippedFramesCount,
            meanImageSharpness: obsSharp > 0 ? obsSharp : nil,
            meanDepthConfidence: obsConf,
            warnings: warnings,
            qualitySummaryText: summaryParts.joined(separator: " • ")
        )
    }
}
