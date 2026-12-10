#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir="$(mktemp -d "${TMPDIR:-/tmp}/scanmerge-preview-test.XXXXXX")"
trap 'rm -rf "$build_dir"' EXIT
xcrun --sdk "${SDKROOT:-macosx}" swiftc -O -parse-as-library -target arm64-apple-macosx14.0 \
  Sources/ScanMergeStudioMac/RawCapturePreview*.swift Tests/RawCapturePreviewTests.swift \
  -o "$build_dir/RawCapturePreviewTests"
"$build_dir/RawCapturePreviewTests" "$@"
