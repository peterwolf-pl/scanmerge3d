# Multi-session metric network

Run after extracting marker observations for each capture:

```bash
python -m scanmerge3d.network room-a.json room-b.json room-c.json --output network.json
```

The first session defines the reference frame. Three consistent common tags are needed for a direct edge. A scan can connect indirectly through intermediate sessions. A quality-ranked spanning tree initializes metric rigid poses, then SciPy robust least-squares jointly minimizes shared 3D corner residuals with a sparse Jacobian. The reference stays fixed. No scale changes.

The result includes connected transforms, disconnected sessions, rejected edges and post-optimization residuals. Export readiness is false when a session is disconnected, the optimizer fails to converge, or any accepted edge has a tag residual exceeding the threshold. This is intentionally conservative; do not silently discard a conflicting loop.

This is global optimization of session-level 3D tag constraints, not camera bundle adjustment, ICP, surveyed control-point adjustment or uncertainty estimation. It cannot correct intra-session ARKit drift. It assumes correct marker identity across the project. The 100-session prototype optimization limit bounds all-pairs work and is not a storage limit. Larger projects need spatial/marker indexing and staged optimization. Real hardware and independent checkpoint validation are pending.

## Submap Bundle Adjustment Validation Gate (Phase 1.2)

Submap pose-graph / bundle adjustment proposals (`submap_ba.optimize_submaps`) are treated as untrusted proposals until accepted by `refinement_gate.apply_submap_proposal`:

- **Checks enforced:** optimizer convergence, finite metric SE(3) transforms (no scale/reflection), sufficient non-collinear tag connectivity reaching the reference gauge (`unsupported_submaps == []`, `active_tags >= 3`, `tag_observations >= 3`), positive tag depth, non-worsening reprojection RMSE (`<= 3.0 px`) and overlap ICP RMSE, bounded pivot corrections (`<= 0.10 m`, `<= 5.0 deg`), unchanged fixed sessions during incremental extension, and non-worsening independent checkpoint errors when supplied.
- **Fail-closed behavior & provenance:** Validation applies uniformly across standard `/api/network`, strict `/api/merge`, incremental `/api/network` (`base_job`), single-session `/api/reconstruct` BA, and saved `network.json` loading (`validate_saved_network` verifies the SHA-256 `submap_acceptance` digest and rejects legacy ungated `submap_corrections`). Rejected proposals never overwrite accepted poses or submap corrections; instead they are retained under `rejected_submap_proposal` alongside `submap_validation` and `refinement_warning` / `merge_refinement_warning`.

Status: implemented and tested on synthetic fixtures (`tests/test_refinement_gate.py`, `tests/test_submap_ba.py`, `tests/test_studio.py`); independent physical checkpoint validation remains pending.

## Graphical Marker Connectivity Network & Independent Checkpoints (Phase 3.3)

- **Connectivity graph (`marker_network.py`, `GET /api/network/graph`, `studio.html`):** Models sessions as nodes and pairwise shared-marker constraints as edges, reporting shared/accepted/rejected marker counts, registration residual RMSE, geometric conditioning (SVD singular-value ratio & spatial span of marker centroids), independent checkpoint validation status, weak/marginal/rejected edges, disconnected sessions, and actionable capture recommendations. Preserves the minimum 3-tag registration requirement while guiding operators toward a 4–6 shared-marker operational target.
- **Independent checkpoints (`Registry.is_checkpoint`, `capture.py`, `submap_ba.py`):** Markers flagged `is_checkpoint = true` are routed by `capture.extract()` into `checkpoint_corners` (never into registration `corners`) and excluded from `submap_ba.optimize_submaps()`, allowing `marker_network.evaluate_checkpoints()` to score either surveyed (`x_m`, `y_m`, `z_m`) or cross-session withheld discrepancy independently. Every `network.json` emitted by `_compute_network` and `_run_extend_network` includes `marker_connectivity` and `independent_validation`.

Status: implemented and tested on synthetic fixtures (`tests/test_apriltag_intelligence.py`); physical museum checkpoint validation remains pending.
