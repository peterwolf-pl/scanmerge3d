#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PIN=94be783968e5091bcc9972c72c84fd63efce2935
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
git clone --depth 1 --branch v3.4.5 https://github.com/AprilRobotics/apriltag.git "$tmp/upstream"
test "$(git -C "$tmp/upstream" rev-parse HEAD)" = "$PIN"
mkdir -p Vendor
if test -e Vendor/AprilTag; then
  echo "Vendor/AprilTag already exists; remove manually to reinstall" >&2
  exit 1
fi
mkdir "$tmp/AprilTag"
cp "$tmp/upstream"/apriltag{,_quad_thresh,_pose}.{c,h} "$tmp/AprilTag/" 2>/dev/null || {
  cp "$tmp/upstream"/apriltag.c "$tmp/upstream"/apriltag.h "$tmp/upstream"/apriltag_quad_thresh.c "$tmp/upstream"/apriltag_pose.{c,h} "$tmp/AprilTag/"
}
cp "$tmp/upstream"/tag36h11.{c,h} "$tmp/AprilTag/"
cp -R "$tmp/upstream/common" "$tmp/AprilTag/common"
find "$tmp/AprilTag/common" -type f ! -name '*.c' ! -name '*.h' -delete
for license in LICENSE.md LICENSE; do
  if test -f "$tmp/upstream/$license"; then cp "$tmp/upstream/$license" "$tmp/AprilTag/"; fi
done
mv "$tmp/AprilTag" Vendor/AprilTag
echo "Prepared AprilTag v3.4.5 ($PIN)"
