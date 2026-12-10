#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [ -f Vendor/AprilTag/apriltag.c ]; then
  mkdir -p "$tmp/obj"
  c_objs=()
  for src in Sources/AprilTagBridge.c Vendor/AprilTag/*.c Vendor/AprilTag/common/*.c; do
    obj="$tmp/obj/$(basename "$src" .c)_$(cksum <<< "$src" | awk '{print $1}').o"
    clang -O2 -std=gnu99 -w -IVendor/AprilTag -ISources -c "$src" -o "$obj"
    c_objs+=("$obj")
  done
  swiftc -O -import-objc-header Sources/AprilTagBridge.h \
    Sources/AdaptiveAprilTagController.swift Sources/CaptureCompletionAssistant.swift Sources/CapturePolicy.swift Sources/CaptureSettings.swift Sources/CoverageProgress.swift Sources/NextBestViewAdvisor.swift Sources/ObjectOrbit.swift \
    Sources/RoomGuidance.swift Sources/TagFrameScheduling.swift Sources/TagReadinessTracker.swift Sources/TransferRetryPolicy.swift \
    PolicyTests/main.swift "${c_objs[@]}" -lm -lpthread -o "$tmp/check"
else
  echo "Note: Vendor/AprilTag missing; skipping AprilTagBridge C checks (run apps/ios/prepare-apriltag.sh to enable)"
  swiftc -O -DSKIP_APRILTAG_C \
    Sources/AdaptiveAprilTagController.swift Sources/CaptureCompletionAssistant.swift Sources/CapturePolicy.swift Sources/CaptureSettings.swift Sources/CoverageProgress.swift Sources/NextBestViewAdvisor.swift Sources/ObjectOrbit.swift \
    Sources/RoomGuidance.swift Sources/TagFrameScheduling.swift Sources/TagReadinessTracker.swift Sources/TransferRetryPolicy.swift \
    PolicyTests/main.swift -o "$tmp/check"
fi
"$tmp/check"
