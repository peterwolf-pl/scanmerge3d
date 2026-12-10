# Conservative ICP proposal

The initial ICP implementation uses trimmed point-to-point nearest-neighbor registration on at most 100,000 sampled points from each already-aligned binary PLY export. It is not GICP or point-to-plane ICP. It rejects nearly planar overlap, bounds the correction to 30 mm at the source centroid and 2 degrees, and checks overlap and the clipped RMSE over a fixed population. These are engineering safeguards, not evidence of absolute accuracy.

For a completed pairwise Studio job, run:

```bash
python -m scanmerge3d.refine source-aligned.ply target.ply --source-tags source.json --target-tags target.json --alignment alignment.json --output refinement-proposal.json
```

The proposed transformation is checked against the original three or more consistent AprilTags. The marker gate rejects a correction that raises any previously consistent marker above the 15 mm threshold or worsens it by more than 2 mm. These provisional thresholds can be tuned after field testing. Marker checks are not independent checkpoints. A proposal always requires human review and never overwrites network transforms or originals. No integration into the global graph yet.

ICP can incorrectly align repeated machines, long walls or partially overlapping geometry even with a small residual. Use independent measurements before accepting a proposed change.

## Hierarchical Submap Bundle Adjustment (Phase 6.1)

`src/scanmerge3d/submap_ba.py` and `src/scanmerge3d/refinement_gate.py` provide scalable, fail-closed submap refinement:

- **Adaptive submap partitioning & smooth SLERP boundaries:** `partition_submaps(..., adaptive=True)` triggers cuts at segment boundaries or significant cumulative camera translation/rotation, while `interpolate_submap_correction(...)` applies monotonic SLERP SE(3) blending across contiguous submap seams inside `tiles.py`.
- **Spatial indexing & loop closures:** Overlap candidates use `AABBTree` (`query_pairs`), tagging cross-session and distant intra-session ICP links as `loop_closure_links`.
- **Robust loss, Jacobian Hessian uncertainty & degeneracy gating:** `optimize_submaps` reports pose Hessian `condition_number`, $1\sigma$ translation/rotation uncertainties, and `degenerate` status. `apply_submap_proposal` rejects degenerate proposals fail-closed and preserves the last accepted transforms.
- **Hierarchical optimization:** `hierarchical_optimize_submaps` optimizes across `submap`, `session`, `room`, `floor`, and `building` levels and is exposed in Web Studio (`/api/network` `ba_level`, `adaptive_submaps`, `interpolate_submaps`).

## Independent Measurement Validation Workspace (Phase 6.3)

`src/scanmerge3d/validation_workspace.py`, `/api/validation/*`, and `scanmerge3d validate` track external physical ground-truth measurements (`laser_distance`, `scale_bar`, `surveyed_marker`, `independent_checkpoint`, `machine_dimension`, `floor_elevation`) and report MAE, RMSE, median, max, P95, and signed systematic bias completely separated from in-sample optimization residuals and registration uncertainty indicators.
