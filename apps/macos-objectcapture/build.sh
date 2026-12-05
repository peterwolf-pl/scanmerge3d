#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build/release
swiftc -O -target arm64-apple-macosx14.0 \
  Sources/ScanMergeObjectCapture/main.swift \
  -o .build/release/scanmerge-objectcapture
echo "Built .build/release/scanmerge-objectcapture"
