#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
swiftc Sources/CapturePolicy.swift Sources/CoverageProgress.swift Sources/ObjectOrbit.swift Sources/RoomGuidance.swift PolicyTests/main.swift -o "$tmp/check"
"$tmp/check"
