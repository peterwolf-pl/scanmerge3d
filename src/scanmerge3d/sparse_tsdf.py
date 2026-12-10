"""Optional sparse voxel-block-hashed TSDF backend with empty-space skipping and out-of-core spill (Phase 5.2)."""
from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
import shutil
import tempfile
import numpy as np
from skimage.measure import marching_cubes

from .capture import projection
from .fusion import NoSurface


class SparseVolume:
    """Sparse block-hashed TSDF volume compatible with `fusion.Volume` metric coordinates.

    Allocates only cubic voxel blocks (default 8^3) intersected by valid depth observations,
    skipping empty space and optionally spilling LRU cold blocks to disk for tight RAM limits.
    """

    def __init__(
        self,
        origin,
        start,
        stop,
        voxel: float = 0.02,
        truncation: float | None = None,
        block_size: int = 8,
        max_blocks_in_memory: int = 2048,
        out_of_core: bool = False,
    ):
        self.grid_origin = np.asarray(origin, dtype=float)
        self.grid_start = np.asarray(start, dtype=int)
        stop_arr = np.asarray(stop, dtype=int)
        shape = tuple(int(n) for n in stop_arr - self.grid_start + 1)
        if (
            self.grid_origin.shape != (3,)
            or self.grid_start.shape != (3,)
            or stop_arr.shape != (3,)
            or not np.isfinite(self.grid_origin).all()
            or not 0.003 <= float(voxel) <= 0.2
            or min(shape) < 2
        ):
            raise ValueError("Invalid sparse lattice parameters")

        self.voxel = float(voxel)
        self.trunc = float(4.0 * self.voxel if truncation is None else truncation)
        self.lower = self.grid_origin + self.grid_start * self.voxel
        self.shape = shape
        self.block_size = max(4, min(16, int(block_size)))
        self.max_blocks_in_memory = max(16, int(max_blocks_in_memory))
        self.out_of_core = bool(out_of_core)
        self._spill_dir: Path | None = None
        if self.out_of_core:
            self._spill_dir = Path(tempfile.mkdtemp(prefix="scanmerge_sparse_"))
        self._spilled_blocks: set[tuple[int, int, int]] = set()
        # key (bx, by, bz) -> [values (B,B,B) f32, weights (B,B,B) f32]
        self._blocks: OrderedDict[tuple[int, int, int], list[np.ndarray]] = OrderedDict()
        self.frames = 0
        self.skipped_empty_blocks = 0
        self.allocated_blocks_total = 0
        self.spilled_block_count = 0

    @classmethod
    def from_grid(
        cls,
        origin,
        start,
        stop,
        voxel: float,
        block_size: int = 8,
        max_blocks_in_memory: int = 2048,
        out_of_core: bool = False,
    ) -> SparseVolume:
        return cls(
            origin=origin,
            start=start,
            stop=stop,
            voxel=voxel,
            block_size=block_size,
            max_blocks_in_memory=max_blocks_in_memory,
            out_of_core=out_of_core,
        )

    def close(self) -> None:
        if self._spill_dir is not None:
            shutil.rmtree(self._spill_dir, ignore_errors=True)
            self._spill_dir = None

    def __del__(self):
        self.close()

    def _block_file(self, key: tuple[int, int, int]) -> Path:
        assert self._spill_dir is not None
        return self._spill_dir / f"b_{key[0]}_{key[1]}_{key[2]}.npz"

    def _evict_if_needed(self) -> None:
        if not self.out_of_core or self._spill_dir is None:
            return
        while len(self._blocks) > self.max_blocks_in_memory:
            k, (val, wt) = self._blocks.popitem(last=False)
            np.savez(self._block_file(k), values=val, weights=wt)
            self._spilled_blocks.add(k)
            self.spilled_block_count += 1

    def _get_or_create_block(self, key: tuple[int, int, int]) -> list[np.ndarray]:
        if key in self._blocks:
            self._blocks.move_to_end(key)
            return self._blocks[key]
        if key in self._spilled_blocks and self._spill_dir is not None:
            f = self._block_file(key)
            with np.load(f) as data:
                pair = [np.array(data["values"], dtype=np.float32), np.array(data["weights"], dtype=np.float32)]
            self._spilled_blocks.remove(key)
            f.unlink(missing_ok=True)
            self._blocks[key] = pair
            self._evict_if_needed()
            return pair
        b = self.block_size
        pair = [np.zeros((b, b, b), dtype=np.float32), np.zeros((b, b, b), dtype=np.float32)]
        self._blocks[key] = pair
        self.allocated_blocks_total += 1
        self._evict_if_needed()
        return pair

    def _all_block_keys(self) -> list[tuple[int, int, int]]:
        return sorted(set(self._blocks.keys()) | self._spilled_blocks)

    def telemetry(self) -> dict:
        bytes_per_block = 2 * (self.block_size ** 3) * 4
        dense_voxels = math.prod(self.shape)
        active_blocks = len(self._blocks) + len(self._spilled_blocks)
        return {
            "block_size": self.block_size,
            "active_blocks": active_blocks,
            "resident_blocks": len(self._blocks),
            "spilled_blocks": len(self._spilled_blocks),
            "spilled_events": self.spilled_block_count,
            "skipped_empty_blocks": self.skipped_empty_blocks,
            "dense_voxels": dense_voxels,
            "sparse_allocated_voxels": active_blocks * (self.block_size ** 3),
            "sparse_memory_bytes": len(self._blocks) * bytes_per_block,
            "dense_equivalent_bytes": dense_voxels * 8,
            "sparsity_ratio": round((active_blocks * (self.block_size ** 3)) / max(1, dense_voxels), 4),
        }

    def integrate(self, depth, confidence, K, T, rgb_size, min_confidence=2):
        depth = np.asarray(depth, dtype=float)
        confidence = np.asarray(confidence)
        K, T = np.asarray(K, dtype=float), np.asarray(T, dtype=float)
        P = projection(K, T)
        if depth.ndim != 2 or confidence.shape != depth.shape or min_confidence not in (0, 1, 2):
            raise ValueError("Invalid depth raster or sampling settings")
        w_rgb, h_rgb = rgb_size
        h, w = depth.shape
        if min(w, h, w_rgb, h_rgb) <= 0:
            raise ValueError("Invalid dimensions")

        pad_d = np.pad(depth, 1, mode="edge")
        jump = np.maximum.reduce([
            np.abs(pad_d[1:-1, 1:-1] - pad_d[:-2, 1:-1]),
            np.abs(pad_d[1:-1, 1:-1] - pad_d[2:, 1:-1]),
            np.abs(pad_d[1:-1, 1:-1] - pad_d[1:-1, :-2]),
            np.abs(pad_d[1:-1, 1:-1] - pad_d[1:-1, 2:]),
        ])
        valid_px = (
            np.isfinite(depth)
            & (depth >= 0.15)
            & (depth <= 5.0)
            & (confidence >= min_confidence)
            & (confidence <= 2)
            & (jump <= np.maximum(0.06, 0.04 * depth))
        )
        if not np.any(valid_px):
            self.frames += 1
            return

        # Empty-space skipping: backproject valid surface pixels + ±trunc band to discover active blocks.
        py, px = np.nonzero(valid_px)
        d_sel = depth[py, px]
        uv_rgb_x = (px.astype(float) + 0.5) * (w_rgb / float(w)) - 0.5
        uv_rgb_y = (py.astype(float) + 0.5) * (h_rgb / float(h)) - 0.5
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        if fx <= 0 or fy <= 0:
            raise ValueError("Invalid camera intrinsics")

        dir_x = (uv_rgb_x - cx) / fx
        dir_y = -(uv_rgb_y - cy) / fy  # ARKit Y up, -Z forward

        active_blocks: set[tuple[int, int, int]] = set()
        b = self.block_size
        nx, ny, nz = self.shape
        max_bx = (nx - 1) // b
        max_by = (ny - 1) // b
        max_bz = (nz - 1) // b

        R = T[:3, :3]
        t_cam = T[:3, 3]
        for mult in (-1.0, 0.0, 1.0):
            z_band = np.clip(d_sel + mult * self.trunc, 0.05, 5.5)
            cam_pts = np.column_stack([dir_x * z_band, dir_y * z_band, -z_band])
            world_pts = cam_pts @ R.T + t_cam
            gx = np.floor((world_pts[:, 0] - self.lower[0]) / self.voxel).astype(int)
            gy = np.floor((world_pts[:, 1] - self.lower[1]) / self.voxel).astype(int)
            gz = np.floor((world_pts[:, 2] - self.lower[2]) / self.voxel).astype(int)
            in_bounds = (
                (gx >= 0) & (gx < nx)
                & (gy >= 0) & (gy < ny)
                & (gz >= 0) & (gz < nz)
            )
            if not np.any(in_bounds):
                continue
            bx = np.clip(gx[in_bounds] // b, 0, max_bx)
            by = np.clip(gy[in_bounds] // b, 0, max_by)
            bz = np.clip(gz[in_bounds] // b, 0, max_bz)
            for key in zip(bx.tolist(), by.tolist(), bz.tolist()):
                active_blocks.add(key)

        total_possible_blocks = (max_bx + 1) * (max_by + 1) * (max_bz + 1)
        self.skipped_empty_blocks += max(0, total_possible_blocks - len(active_blocks))

        sx = w / float(w_rgb)
        sy = h / float(h_rgb)
        z_max = 5.0 + self.trunc
        for key in sorted(active_blocks):
            bx, by, bz = key
            x0, x1 = bx * b, min((bx + 1) * b, nx)
            y0, y1 = by * b, min((by + 1) * b, ny)
            z0, z1 = bz * b, min((bz + 1) * b, nz)
            xs = (np.arange(x0, x1) + self.grid_start[0]) * self.voxel + self.grid_origin[0]
            ys = (np.arange(y0, y1) + self.grid_start[1]) * self.voxel + self.grid_origin[1]
            zs = (np.arange(z0, z1) + self.grid_start[2]) * self.voxel + self.grid_origin[2]

            gx_g, gy_g, gz_g = np.meshgrid(xs, ys, zs, indexing="ij")
            pts = np.column_stack([gx_g.ravel(), gy_g.ravel(), gz_g.ravel()])
            q = pts @ P[:, :3].T + P[:, 3]
            z = q[:, 2]
            ok = (z > 0.15) & (z <= z_max)
            if not np.any(ok):
                continue
            u = np.empty_like(z)
            v = np.empty_like(z)
            u[ok] = q[ok, 0] / z[ok]
            v[ok] = q[ok, 1] / z[ok]
            ok &= (u >= -0.5) & (u <= w_rgb - 0.5) & (v >= -0.5) & (v <= h_rgb - 0.5)
            if not np.any(ok):
                continue

            ix = np.clip(np.rint(u[ok] * sx).astype(int), 0, w - 1)
            iy = np.clip(np.rint(v[ok] * sy).astype(int), 0, h - 1)
            m_ok = valid_px[iy, ix]
            if not np.any(m_ok):
                continue

            idx_local = np.flatnonzero(ok)[m_ok]
            sdf = depth[iy[m_ok], ix[m_ok]] - z[idx_local]
            keep = sdf >= -self.trunc
            if not np.any(keep):
                continue

            idx_local = idx_local[keep]
            d_good = depth[iy[m_ok], ix[m_ok]][keep]
            c_good = confidence[iy[m_ok], ix[m_ok]][keep].astype(int)
            tsdf = np.clip(sdf[keep] / self.trunc, -1.0, 1.0).astype(np.float32)
            range_w = np.clip(1.5 / np.maximum(d_good, 1.0), 0.35, 1.0)
            add_w = (np.choose(c_good, [0.25, 0.5, 1.0]) * range_w).astype(np.float32)

            lx = idx_local // ((y1 - y0) * (z1 - z0))
            rem = idx_local % ((y1 - y0) * (z1 - z0))
            ly = rem // (z1 - z0)
            lz = rem % (z1 - z0)

            val, wt = self._get_or_create_block(key)
            old_w = wt[lx, ly, lz]
            new_w = old_w + add_w
            val[lx, ly, lz] = (val[lx, ly, lz] * old_w + tsdf * add_w) / new_w
            wt[lx, ly, lz] = new_w

        self.frames += 1

    def mesh(self, min_weight: float = 2.0, grid_coordinates: bool = False):
        keys = self._all_block_keys()
        if not keys:
            raise NoSurface("No surface above minimum weight")

        # Assemble minimal dense bounding lattice around only active blocks with positive weight >= min_weight.
        active_coords = []
        for k in keys:
            val, wt = self._get_or_create_block(k)
            if np.any(wt >= min_weight):
                active_coords.append(k)
        if not active_coords:
            raise NoSurface("No surface above minimum weight")

        b = self.block_size
        bx_arr = np.array(active_coords)
        b_min = bx_arr.min(axis=0)
        b_max = bx_arr.max(axis=0)

        nx, ny, nz = self.shape
        x0 = int(b_min[0] * b)
        y0 = int(b_min[1] * b)
        z0 = int(b_min[2] * b)
        x1 = min(nx, int((b_max[0] + 1) * b) + 1)
        y1 = min(ny, int((b_max[1] + 1) * b) + 1)
        z1 = min(nz, int((b_max[2] + 1) * b) + 1)

        sub_shape = (x1 - x0, y1 - y0, z1 - z0)
        if min(sub_shape) < 2:
            raise NoSurface("Active region thinner than marching-cubes cell")

        values = np.full(sub_shape, np.nan, dtype=np.float32)
        weights = np.zeros(sub_shape, dtype=np.float32)
        for k in keys:
            bx, by, bz = k
            sx0, sy0, sz0 = bx * b, by * b, bz * b
            sx1 = min(x1, sx0 + b)
            sy1 = min(y1, sy0 + b)
            sz1 = min(z1, sz0 + b)
            if sx1 <= x0 or sy1 <= y0 or sz1 <= z0 or sx0 >= x1 or sy0 >= y1 or sz0 >= z1:
                continue
            val, wt = self._get_or_create_block(k)
            dx0, dy0, dz0 = max(x0, sx0), max(y0, sy0), max(z0, sz0)
            lx0, ly0, lz0 = dx0 - sx0, dy0 - sy0, dz0 - sz0
            lx1, ly1, lz1 = sx1 - sx0, sy1 - sy0, sz1 - sz0
            weights[dx0 - x0 : sx1 - x0, dy0 - y0 : sy1 - y0, dz0 - z0 : sz1 - z0] = wt[lx0:lx1, ly0:ly1, lz0:lz1]
            values[dx0 - x0 : sx1 - x0, dy0 - y0 : sy1 - y0, dz0 - z0 : sz1 - z0] = val[lx0:lx1, ly0:ly1, lz0:lz1]

        known = weights >= min_weight
        if not np.any(known) or not np.any(values[known] < 0) or not np.any(values[known] > 0):
            raise NoSurface("No zero-crossing surface above minimum weight")

        field = np.where(known, values, np.float32(1.0))
        try:
            v, f, _, _ = marching_cubes(field, level=0.0, allow_degenerate=False, mask=known)
        except (ValueError, RuntimeError) as exc:
            raise NoSurface("Marching cubes produced no mesh") from exc
        if len(f) == 0:
            raise NoSurface("Marching cubes returned empty mesh")

        cell = np.floor(v[f].mean(axis=1) + 1e-6).astype(int)
        cell = np.clip(cell, 0, np.asarray(sub_shape) - 2)
        valid_tri = np.ones(len(f), dtype=bool)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    valid_tri &= known[cell[:, 0] + dx, cell[:, 1] + dy, cell[:, 2] + dz]
        f = f[valid_tri]
        if len(f) == 0:
            raise NoSurface("No fully observed surface cells")
        used, inv = np.unique(f.ravel(), return_inverse=True)
        v = v[used].astype(float)
        f = inv.reshape(-1, 3)

        offset = np.array([x0, y0, z0], dtype=float)
        if grid_coordinates:
            return v + offset, f
        return self.lower + (v + offset) * self.voxel, f
