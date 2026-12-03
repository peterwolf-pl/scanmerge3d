# Quality gates

Current automated tests check generated marker decoding, label PDF and registry creation, rejection of out-of-range IDs, duplicate sheet IDs and overwrites, recovery of a known rigid transform despite one bad tag, and rejection of insufficient or grossly scaled correspondences.

The default 15 mm tag RMSE gate is provisional. Registration residual is not absolute accuracy. The initial consensus algorithm requires at least three tags by default; it does not yet estimate uncertainty, enforce spatial distribution, compare competing hypotheses or optimize loop closures.

Field gate: independently measure dimensions and checkpoints, repeat scan sessions across devices, report errors per room and machine, and reject disconnected or ambiguous geometry. Never claim millimeter accuracy based on synthetic tests.
