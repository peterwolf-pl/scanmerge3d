"""Spatially indexed view-dependent LOD and screen-space error (SSE) streaming planner (Phase 11.1)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from .spatial_index import AABBTree


def _clip_frustum_visible(PV: np.ndarray, _w: int, _h: int, lo: np.ndarray, hi: np.ndarray, pad: float) -> bool:
    p_lo = lo - pad
    p_hi = hi + pad
    xs = (p_lo[0], p_hi[0])
    ys = (p_lo[1], p_hi[1])
    zs = (p_lo[2], p_hi[2])
    corners = np.array([[x, y, z, 1.0] for z in zs for y in ys for x in xs], dtype=float)
    clip = corners @ PV.T
    x, y, z, w = clip[:, 0], clip[:, 1], clip[:, 2], clip[:, 3]
    if np.all(x + w < 0.0) or np.all(-x + w < 0.0):
        return False
    if np.all(y + w < 0.0) or np.all(-y + w < 0.0):
        return False
    if np.all(z + w < 0.0) or np.all(-z + w < 0.0):
        return False
    return True


def _build_projection(eye: np.ndarray, forward: np.ndarray, right: np.ndarray, up: np.ndarray, aspect: float, fov_rad: float) -> np.ndarray:
    f = 1.0 / math.tan(0.5 * fov_rad)
    n, far = 0.05, 500.0
    R = np.vstack([right, up, -forward])
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = -R @ eye
    P = np.zeros((4, 4), dtype=float)
    P[0, 0] = f / max(aspect, 1e-3)
    P[1, 1] = f
    P[2, 2] = (far + n) / (n - far)
    P[2, 3] = (2.0 * far * n) / (n - far)
    P[3, 2] = -1.0
    return P @ T


class SpatialSceneStreamer:
    """Selects view-dependent LODs and background prefetch queues within GPU memory budgets."""

    def __init__(self, scene_manifest: dict):
        self.manifest = scene_manifest
        self.tiles = list(scene_manifest.get("tiles", []))
        self.objects = list(scene_manifest.get("objects", []))
        boxes = [(np.asarray(t["bounds_m"][0], float), np.asarray(t["bounds_m"][1], float)) for t in self.tiles]
        self.tree = AABBTree(boxes) if boxes else None

    @classmethod
    def from_scene_dir(cls, scene_dir: Path) -> "SpatialSceneStreamer":
        return cls(json.loads((Path(scene_dir) / "scene.json").read_text(encoding="utf-8")))

    def plan_frame(
        self,
        eye: list[float],
        target: list[float],
        *,
        viewport_height: int = 720,
        aspect: float = 16.0 / 9.0,
        fov_deg: float = 60.0,
        max_sse_px: float = 2.5,
        memory_budget_bytes: int = 384 * 1024 * 1024,
        max_assets: int = 48,
    ) -> dict:
        eye_v = np.asarray(eye, dtype=float)
        tgt_v = np.asarray(target, dtype=float)
        fwd = tgt_v - eye_v
        nrm = float(np.linalg.norm(fwd))
        fwd = fwd / nrm if nrm > 1e-9 else np.array([0.0, 0.0, -1.0], dtype=float)
        up_ref = np.array([0.0, 1.0, 0.0], dtype=float)
        if abs(float(np.dot(fwd, up_ref))) > 0.99:
            up_ref = np.array([0.0, 0.0, 1.0], dtype=float)
        right = np.cross(fwd, up_ref)
        right /= max(float(np.linalg.norm(right)), 1e-9)
        up = np.cross(right, fwd)

        fov_rad = math.radians(max(15.0, min(120.0, fov_deg)))
        tan_half = math.tan(0.5 * fov_rad)

        pv = _build_projection(eye_v, fwd, right, up, aspect, fov_rad)
        cand_indices = (
            self.tree.query_frustum(pv, 1, 1, 0.25, _clip_frustum_visible)
            if self.tree is not None
            else []
        )

        # Evaluate tiles inside expanded frustum via exact screen-space error (SSE)
        selected = []
        prefetch = []
        used_bytes = 0
        for ti in cand_indices:
            t = self.tiles[ti]
            lo, hi = np.asarray(t["bounds_m"][0], float), np.asarray(t["bounds_m"][1], float)
            center = 0.5 * (lo + hi)
            radius = 0.5 * float(np.linalg.norm(hi - lo))
            dist = max(0.1, float(np.linalg.norm(center - eye_v)) - radius)
            levels = sorted(t.get("levels", []), key=lambda l: int(l.get("level", 0)))
            if not levels:
                continue

            # Pick coarsest LOD whose projected screen-space error <= max_sse_px; refine to highest if needed
            picked = levels[0]
            for lv in reversed(levels):
                geom_err = float(lv.get("geometric_error_m", 0.005 * (2 ** int(lv.get("level", 0)))))
                sse_px = (geom_err * viewport_height) / (2.0 * dist * tan_half)
                if sse_px <= max_sse_px:
                    picked = lv
                    break
            sz = int(picked.get("bytes", 0))
            rec = {
                "id": t["id"],
                "uri": picked["uri"],
                "level": int(picked.get("level", 0)),
                "bytes": sz,
                "distance_m": round(dist, 3),
                "projected_radius_px": round((radius * viewport_height) / (2.0 * dist * tan_half), 1),
            }
            if len(selected) < max_assets and used_bytes + sz <= memory_budget_bytes:
                selected.append(rec)
                used_bytes += sz
            else:
                prefetch.append(rec)

        return {
            "schema_version": 1,
            "scene_name": Path(self.manifest.get("source_tileset_sha256", "")).name or self.manifest.get("reference"),
            "frustum_candidates": len(cand_indices),
            "selected_assets": selected,
            "background_prefetch": prefetch[:8],
            "budget_bytes": int(memory_budget_bytes),
            "used_bytes": int(used_bytes),
            "compression": {
                "geometry": "indexed_float32_local_origin_glb",
                "texture": "png_archival_or_optional_ktx2",
            },
        }
