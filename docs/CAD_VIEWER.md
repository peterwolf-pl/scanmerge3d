# CAD plan and 3D preview

Copy DXF drawings into the workspace plans directory, with filenames matching floor IDs (e.g. Ground.dxf). Select the file in Studio. The importer reads modelspace, supported line/curve geometry and nested block references, retains layers and source XY coordinates, and converts units to meters using $INSUNITS. For unknown/unitless files enter a verified meters-per-drawing-unit value manually. Unsupported entities are listed; this is not a full CAD rendering engine. No original DXF is edited. Large plans have a 250,000-vertex display cap.

DWG is not read directly. Export to DXF in your CAD application or use a separately installed ODA converter; automatic DWG conversion is not yet implemented.

Pan and zoom the 2D view, toggle layers, enable click-to-place and select a marker position. Fill measured marker size and height and save to SQLite. Marker coordinates are approximate CAD metadata, not surveyed constraints. Original DXF files remain unmodified on disk.

## CAD Calibration & 4-Layer Visual Comparison (Phase 6.2)

- **CAD-to-scan registration (`src/scanmerge3d/cad_registration.py`, `POST /api/cad/register`):** Computes rigid metric SE(2)/SE(3) transforms from `>= 3` non-collinear control pairs (`scale = 1.0`). Uniform similarity scaling is forbidden unless BOTH `allow_similarity=True` and `uncalibrated_drawing=True` explicitly mark an uncalibrated paper drawing. Withheld checkpoints are checked for coordinate/ID disjointness and are never fitted.
- **4-layer overlay comparison (`POST /api/cad/compare` & `#planCanvas`):** Overlays transformed `Original CAD Plan` (`cad_original`), `LiDAR-Derived Floorplan` (`lidar_derived`), `RoomPlan Geometry` (`roomplan`), and `Registered Reconstruction` (`registered_reconstruction`) bounds alongside `cKDTree` vertex discrepancy statistics.

After a successful alignment job, select up to five cloud exports and display them in the WebGL2 viewer. Rotate, zoom, fit, and toggle color by scan. Each file is sampled to at most 100,000 points with a memory-mapped reader; original PLY files are unchanged. The renderer is local vanilla WebGL2, not Three.js, and needs no external CDN. This is a bounded preview, not full-resolution spatial streaming or a surface mesh. All scans in a job share the chosen reference session frame (Y up).

Automated tests cover metric CAD unit conversion, block transformation and bounded binary PLY sampling. Browser and physical-device verification remain pending.
