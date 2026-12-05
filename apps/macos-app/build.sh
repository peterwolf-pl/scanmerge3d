#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build/ScanMergeStudioMac.app/Contents/MacOS
swiftc -O -parse-as-library -target arm64-apple-macosx14.0 \
  Sources/ScanMergeStudioMac/ScanMergeMacApp.swift \
  -o .build/ScanMergeStudioMac.app/Contents/MacOS/ScanMergeStudioMac
cat > .build/ScanMergeStudioMac.app/Contents/Info.plist <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>ScanMergeStudioMac</string>
  <key>CFBundleIdentifier</key><string>pl.scanmerge3d.studiomac</string>
  <key>CFBundleName</key><string>ScanMerge3D Mac Studio</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF
echo "Built .build/ScanMergeStudioMac.app"
