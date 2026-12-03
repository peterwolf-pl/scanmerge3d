# ScanMerge3D

Native iOS capture and local Mac reconstruction for cultural heritage, initially the Museum of Artistic Books in Lodz. The full product specification remains in the original `prompt` file.

## Status

Phase 0 foundation: printable AprilTag 36h11 labels, per-sheet marker registry, metric rigid registration from ordered 3D tag corners, and synthetic regression tests. This is not yet a complete scanner. Native iOS capture, multi-view corner estimation, CAD import, geometry fusion and the desktop UI are pending.

## Run on a Mac

Use Python 3.11-3.13 (native arm64 on Apple Silicon).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
mkdir -p output
scanmerge3d markers --first-id 0 --count 20 --size-mm 75 --output output/markers.pdf
```

Print at 100% / Actual size. Verify the 100 mm calibration line and the black-border width with a physical ruler. Keep the white quiet zone. Do not use adhesive on historic surfaces without conservation approval.

## Register two independent metric coordinate frames

```bash
scanmerge3d align source.json target.json --threshold-mm 15 --output output/alignment.json
```

See docs/DATA_FORMAT.md for the input contract. The resulting transformation maps source points into the target frame. The default minimum is three consistent shared tags. The 15 mm threshold is an experimental residual gate, not absolute accuracy.

The project registry is currently per sheet. Allocate non-overlapping tag ID ranges across sheets in the same project until a persistent global registry is implemented.

## Development

See AGENTS.md and docs/ARCHITECTURE.md. Keep the original data immutable. Never add actual museum scans or floor plans to this public repository.
