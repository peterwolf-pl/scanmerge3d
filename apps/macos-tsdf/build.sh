#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build/release
swiftc -O -target arm64-apple-macosx14.0 \
  Sources/ScanMergeMetalTSDF/USDZConverter.swift \
  Sources/ScanMergeMetalTSDF/main.swift \
  -o .build/release/scanmerge-metal-tsdf
echo "Built .build/release/scanmerge-metal-tsdf"
