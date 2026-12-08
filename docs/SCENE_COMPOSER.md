# Scene Composer (reviewed derivative)

A room reconstruction and the separately photographed machines must share the exact reference capture UUID. The composer checks asset hashes and recomputes the original control/checkpoint placement. An oriented box may be attached to a chosen asset version only with an explicit operator review note.

```json
{
  "scene": {"building":"MKA","floor":"Ground","room":"Workshop"},
  "review_note": "Reviewed source room and machine placement",
  "objects": [
    {
      "object_id":"MKA-001",
      "version":"REPLACE_WITH_PUBLISHED_VERSION_UUID",
      "mask":{"center_m":[1,1,2],"half_extents_m":[0.5,0.8,0.5],
              "rotation":[[1,0,0],[0,1,0],[0,0,1]]},
      "mask_review":"Checked box excludes floor, wall and adjacent machines"
    }
  ]
}
```

All example coordinates are illustrative. Rotation is the proper orthonormal box-local-to-reference basis; half extents are in meters. Omit mask to include the model without removing room geometry. A mask removes only triangles whose three vertices are strictly inside the same box. Crossing triangles remain. This is intentionally conservative and may leave duplicate geometry. An incorrect mask can remove real surfaces; inspect each mask before use and review the derivative before publication. No hole filling or automatic segmentation is performed.

```bash
python -m scanmerge3d.compose ~/ScanMergeWorkspace ~/ScanMergeWorkspace/tiles/workshop composition-spec.json ~/ScanMergeWorkspace/compositions/workshop-v1
```

Output contains composition.json, derivative room/*.ply and copies of selected self-contained model assets under objects/. Each object retains its actual object-to-reference similarity transform and checkpoint residual. Consumers must apply that matrix to the asset's full model coordinates. USDZ and GLB are copied as-is, not converted, and the room derivative is not a single combined mesh. Original data is never rewritten. The composed scene deliberately does not appear in the existing room-only GLB streaming viewer until object rendering is supported; otherwise masked room surfaces would disappear without their replacements. No direct visual editing, texture projection or OGC export in this module.

## Hybrid 4-Layer Composition & Coexistence Modes (Phase 9.1)

`src/scanmerge3d/museum_hierarchy.py` (`compose_hybrid_room_scene`, `POST /api/compose/hybrid`) supports four distinct reconstruction layers—`building_context` (LiDAR/RoomPlan), `room_geometry` (TSDF/UV), `machine_assets` (Object Capture), and `mechanical_details` (close-range photogrammetry)—and explicit `coexistence_mode`:
- `coexist`: preserves lower-resolution room geometry alongside overlaid high-resolution machine models (`0` triangles deleted).
- `replace`: masks room triangles inside reviewed machine bounds in the derivative scene while preserving the original unmasked `base_scene` and placement data intact on disk.
