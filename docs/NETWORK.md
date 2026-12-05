# Multi-session metric network

Run after extracting marker observations for each capture:

```bash
python -m scanmerge3d.network room-a.json room-b.json room-c.json --output network.json
```

The first session defines the reference frame. Three consistent common tags are needed for a direct edge. A scan can connect indirectly through intermediate sessions. A quality-ranked spanning tree initializes metric rigid poses, then SciPy robust least-squares jointly minimizes shared 3D corner residuals with a sparse Jacobian. The reference stays fixed. No scale changes.

The result includes connected transforms, disconnected sessions, rejected edges and post-optimization residuals. Export readiness is false when a session is disconnected, the optimizer fails to converge, or any accepted edge has a tag residual exceeding the threshold. This is intentionally conservative; do not silently discard a conflicting loop.

This is global optimization of session-level 3D tag constraints, not camera bundle adjustment, ICP, surveyed control-point adjustment or uncertainty estimation. It cannot correct intra-session ARKit drift. It assumes correct marker identity across the project. The 100-session prototype optimization limit bounds all-pairs work and is not a storage limit. Larger projects need spatial/marker indexing and staged optimization. Real hardware and independent checkpoint validation are pending.
