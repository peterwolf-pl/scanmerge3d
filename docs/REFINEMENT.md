# Conservative ICP proposal

The initial ICP implementation uses trimmed point-to-point nearest-neighbor registration on at most 100,000 sampled points from each already-aligned binary PLY export. It is not GICP or point-to-plane ICP. It rejects nearly planar overlap, bounds the correction to 30 mm at the source centroid and 2 degrees, and checks overlap and the clipped RMSE over a fixed population. These are engineering safeguards, not evidence of absolute accuracy.

For a completed pairwise Studio job, run:

```bash
python -m scanmerge3d.refine source-aligned.ply target.ply --source-tags source.json --target-tags target.json --alignment alignment.json --output refinement-proposal.json
```

The proposed transformation is checked against the original three or more consistent AprilTags. The marker gate rejects a correction that raises any previously consistent marker above the 15 mm threshold or worsens it by more than 2 mm. These provisional thresholds can be tuned after field testing. Marker checks are not independent checkpoints. A proposal always requires human review and never overwrites network transforms or originals. No integration into the global graph yet.

ICP can incorrectly align repeated machines, long walls or partially overlapping geometry even with a small residual. Use independent measurements before accepting a proposed change.
