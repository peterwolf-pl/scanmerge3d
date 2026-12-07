"""Submap pose-graph and AprilTag bundle adjustment to remove ARKit VIO drift."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .calibration import (
    depth_intrinsics,
    has_distortion,
    has_rgb_depth_offset,
    load_calibration,
    undistort_image,
    undistort_pixels,
)
from .capture import ARKIT_FROM_CV, projection
from .layout import FRAME, frame_directories
from .markers import dictionary
from .pointcloud import _raster
from .refine import _estimate_normals
from .refinement_gate import metric_pose
from .spatial_index import AABBTree


def _pivot_se3(vec6: np.ndarray, center: np.ndarray) -> np.ndarray:
    R = Rotation.from_rotvec(vec6[:3]).as_matrix()
    t = vec6[3:]
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = center + t - R @ center
    return T


def _inv_pivot_apply(vec6: np.ndarray, center: np.ndarray, pts: np.ndarray) -> np.ndarray:
    R = Rotation.from_rotvec(vec6[:3]).as_matrix()
    t = vec6[3:]
    return (pts - (center + t)) @ R + center


def _pivot_apply(vec6: np.ndarray, center: np.ndarray, pts: np.ndarray) -> np.ndarray:
    R = Rotation.from_rotvec(vec6[:3]).as_matrix()
    t = vec6[3:]
    return (pts - center) @ R.T + center + t


def partition_submaps(capture_root: Path, frames_per_submap: int = 25) -> list[dict]:
    """Split a capture chronologically into drift-free submaps respecting segment resets."""
    root = Path(capture_root)
    manifest = json.loads((root / "manifest.json").read_text())
    folders = frame_directories(root, manifest)
    if not folders:
        return []
    submaps = []
    cur = []
    cur_seg = None
    for f in folders:
        seg = f.parent.name if manifest.get("schema_version") == 2 else ""
        if cur and (seg != cur_seg or len(cur) >= frames_per_submap):
            submaps.append((cur_seg, cur))
            cur = []
        cur_seg = seg
        cur.append(f)
    if cur:
        submaps.append((cur_seg, cur))

    out = []
    for k, (seg, grp) in enumerate(submaps):
        out.append({
            "session": root.name,
            "submap_idx": k,
            "segment": seg,
            "start_frame": grp[0].name,
            "end_frame": grp[-1].name,
            "index_lo": int(FRAME.fullmatch(grp[0].name)[1]),
            "index_hi": int(FRAME.fullmatch(grp[-1].name)[1]),
            "folders": grp,
        })
    return out


def _sample_submap_cloud(sm: dict, A: np.ndarray, cal: dict | None, limit: int = 240) -> np.ndarray:
    folders = sm["folders"]
    if not folders:
        return np.empty((0, 3), dtype=float)
    picks = [folders[i] for i in np.linspace(0, len(folders) - 1, min(4, len(folders)), dtype=int)]
    use_dist = has_distortion(cal)
    T_rd = np.asarray(cal["T_rgb_depth"], float) if has_rgb_depth_offset(cal) else np.eye(4)
    chunks = []
    map_cache = {}
    for f in picks:
        meta = json.loads((f / "frame.json").read_text())
        if not meta.get("depth") or not meta.get("confidence"):
            continue
        d = _raster(f, meta["depth"], "<f4", "depth.f32le")
        conf = _raster(f, meta["confidence"], "u1", "confidence.u8")
        K = np.asarray(meta["intrinsics"], float)
        w, h = int(meta["rgb_width"]), int(meta["rgb_height"])
        if use_dist:
            Kd = depth_intrinsics(K, (w, h), (d.shape[1], d.shape[0]))
            d = undistort_image(d, Kd, cal["distortion"], map_cache, cv2.INTER_NEAREST)
            conf = undistort_image(conf, Kd, cal["distortion"], map_cache, cv2.INTER_NEAREST)
        pad = np.pad(d, 1, mode="edge")
        jump = np.maximum.reduce([
            np.abs(pad[1:-1, 1:-1] - pad[:-2, 1:-1]),
            np.abs(pad[1:-1, 1:-1] - pad[2:, 1:-1]),
            np.abs(pad[1:-1, 1:-1] - pad[1:-1, :-2]),
            np.abs(pad[1:-1, 1:-1] - pad[1:-1, 2:]),
        ])
        dh, dw = d.shape
        stride = 4 if max(dh, dw) >= 48 else 2
        yy, xx = np.mgrid[0:dh:stride, 0:dw:stride]
        z = d[yy, xx]
        ok = (
            np.isfinite(z) & (z >= 0.15) & (z <= 4.5)
            & (conf[yy, xx] == 2)
            & (jump[yy, xx] <= np.maximum(0.06, 0.04 * np.where(np.isfinite(z), z, 0.0)))
        )
        if not np.any(ok):
            continue
        x, y, z = xx[ok], yy[ok], z[ok].astype(float)
        u = (x + 0.5) * w / dw - 0.5
        v = (y + 0.5) * h / dh - 0.5
        rays = np.linalg.solve(K, np.vstack((u, v, np.ones_like(u))))
        rays *= z / rays[2]
        local = rays.T * [1.0, -1.0, -1.0]
        T_cam = A @ np.asarray(meta["T_arkit_camera"], float) @ T_rd
        world = local @ T_cam[:3, :3].T + T_cam[:3, 3]
        chunks.append(world)
    if not chunks:
        return np.empty((0, 3), dtype=float)
    pts = np.vstack(chunks)
    if len(pts) > limit:
        step = max(1, len(pts) // limit)
        pts = pts[::step][:limit]
    return pts


def _extract_submap_tags(sm: dict, A: np.ndarray, cal: dict | None, sizes: dict[int, float | None], detector):
    use_dist = has_distortion(cal)
    obs = []
    cam_centers = []
    for f in sm["folders"]:
        meta = json.loads((f / "frame.json").read_text())
        K = np.asarray(meta["intrinsics"], float)
        T = A @ np.asarray(meta["T_arkit_camera"], float)
        P_init = projection(K, T)
        cam_centers.append(T[:3, 3])
        detections = []
        tags_path = f / "apriltags.json"
        if tags_path.is_file() and not tags_path.is_symlink():
            data = json.loads(tags_path.read_text())
            if data.get('family') != 'tag36h11':
                raise ValueError('Expected tag36h11 detector observations')
            src_w = float(data.get("image_width") or meta["rgb_width"])
            src_h = float(data.get("image_height") or meta["rgb_height"])
            sx = float(meta["rgb_width"]) / max(src_w, 1.0)
            sy = float(meta["rgb_height"]) / max(src_h, 1.0)
            raw_ids = [int(d["id"]) for d in data.get("detections", [])]
            for d in data.get("detections", []):
                tid = int(d["id"])
                pts = d.get("corners_px")
                if tid in sizes and sizes[tid] is not None and raw_ids.count(tid) == 1 and pts and len(pts) == 4:
                    arr = np.asarray(pts, dtype=float)
                    arr[:, 0] *= sx
                    arr[:, 1] *= sy
                    detections.append((tid, arr))
        else:
            gray = cv2.imread(str(f / "rgb.jpg"), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
            if gray is not None:
                corners, ids, _ = detector.detectMarkers(gray)
                if ids is not None:
                    flat = ids.ravel().tolist()
                    for xy, tid in zip(corners, flat):
                        if tid in sizes and sizes[tid] is not None and flat.count(tid) == 1:
                            detections.append((int(tid), xy.reshape(4, 2).astype(float)))
        for tid, pts in detections:
            if use_dist:
                pts = undistort_pixels(pts, K, cal["distortion"])
            obs.append((tid, P_init, pts, T[:3, 3]))
    return obs, np.asarray(cam_centers, float)


def _triangulate_tag(views: list) -> np.ndarray | None:
    corners = []
    for k in range(4):
        rows = []
        for P, pts, _ in views:
            x, y = pts[k]
            for r in (x * P[2] - P[0], y * P[2] - P[1]):
                n = np.linalg.norm(r)
                if n > 0:
                    rows.append(r / n)
        if len(rows) < 4:
            return None
        _, _, vt = np.linalg.svd(rows, full_matrices=False)
        h = vt[-1]
        if abs(h[3]) < 1e-10:
            return None
        pt = h[:3] / h[3]
        if not np.isfinite(pt).all():
            return None
        corners.append(pt)
    return np.asarray(corners, float)


def optimize_submaps(
    session_paths: dict[str, Path],
    initial_poses: dict[str, np.ndarray],
    registry: dict,
    reference: str,
    fixed_sessions: set[str] | None = None,
    existing_corrections: dict | None = None,
    frames_per_submap: int = 25,
    max_nfev: int = 80,
    progress=None,
) -> dict:
    """Jointly optimize submap SE(3) corrections, tag corners, and overlap geometry."""
    if reference not in session_paths or set(initial_poses) != set(session_paths):
        raise ValueError("Submap inputs must include the reference and exactly one pose per session")
    if registry.get("family", "tag36h11") != "tag36h11":
        raise ValueError("Expected tag36h11 registry")
    # Exclude independent surveyed checkpoints from optimization.
    sizes = {int(m["tag_id"]): m.get("measured_size_m") for m in registry.get("markers", []) if not m.get("is_checkpoint")}
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    detector = cv2.aruco.ArucoDetector(dictionary(), params)
    fixed = set(fixed_sessions or ())

    all_submaps = []
    submaps_by_session = {}
    session_names = sorted(session_paths.keys())
    for s_idx, name in enumerate(session_names):
        if progress is not None:
            progress(s_idx, max(1, len(session_names)), f"Extracting submap features: {name[:12]}")
        root = Path(session_paths[name])
        A = metric_pose(initial_poses[name])
        existing_map = {}
        if name in fixed and existing_corrections and name in existing_corrections:
            for entry in existing_corrections[name]:
                existing_map[(entry["segment"], int(entry["index_lo"]), int(entry["index_hi"]))] = metric_pose(entry["M"])
        cal = load_calibration(root)
        sms = partition_submaps(root, frames_per_submap=frames_per_submap)
        submaps_by_session[name] = []
        ranges = {(s['segment'], s['index_lo'], s['index_hi']) for s in sms}
        if set(existing_map) - ranges:
            raise ValueError(f"Accepted submap partition changed for {name}")
        for sm in sms:
            M_existing = existing_map.get((sm["segment"], sm["index_lo"], sm["index_hi"]), np.eye(4))
            A_eff = M_existing @ A
            obs, cam_centers = _extract_submap_tags(sm, A_eff, cal, sizes, detector)
            cloud = _sample_submap_cloud(sm, A_eff, cal, limit=240)
            pivot = cloud.mean(0) if len(cloud) else (cam_centers.mean(0) if len(cam_centers) else np.zeros(3))
            bounds = (cloud.min(0), cloud.max(0)) if len(cloud) else None
            entry = {
                **sm,
                "session": name,
                "global_idx": len(all_submaps),
                "fixed": name in fixed,
                "M_existing": M_existing,
                "pivot": pivot,
                "cam_centers": cam_centers,
                "cloud": cloud,
                "bounds": bounds,
                "tag_obs": obs,
            }
            all_submaps.append(entry)
            submaps_by_session[name].append(entry)

    if not all_submaps or any(not sms for sms in submaps_by_session.values()):
        return {"submap_corrections": {}, "landmarks": {}, "metrics": {
            "submaps": len(all_submaps), "converged": False, "reason": "empty capture/submap problem"}}

    # Lock the first submap of reference as global gauge anchor if not already fixed
    ref_first = next((sm for sm in all_submaps if sm["session"] == reference), all_submaps[0])
    if not any(sm["fixed"] for sm in all_submaps):
        ref_first["fixed"] = True

    free_submaps = [sm for sm in all_submaps if not sm["fixed"]]
    free_idx = {sm["global_idx"]: i for i, sm in enumerate(free_submaps)}

    # Collect valid AprilTag landmarks (3D corners) and pixel observations
    tag_views: dict[int, list] = {}
    for sm in all_submaps:
        for tid, P_init, pts, cam_c in sm["tag_obs"]:
            tag_views.setdefault(tid, []).append((sm["global_idx"], P_init, pts, cam_c))

    active_tags = {}
    tag_observations = []
    for tid, views in sorted(tag_views.items()):
        if len(views) < 3:
            continue
        centers = np.array([v[3] for v in views])
        if np.max(np.linalg.norm(centers[:, None] - centers[None, :], axis=2)) < 0.05:
            continue
        init_c = _triangulate_tag([(v[1], v[2], v[3]) for v in views])
        if init_c is None:
            continue
        kept = []
        for gidx, P_init, pts, cam_c in views:
            q = init_c @ P_init[:, :3].T + P_init[:, 3]
            if np.any(q[:, 2] <= 0.05):
                continue
            pred = q[:, :2] / q[:, 2:3]
            err = float(np.max(np.linalg.norm(pred - pts, axis=1)))
            if err <= 25.0:
                kept.append((gidx, P_init, pts))
        if len(kept) < 3:
            continue
        t_idx = len(active_tags)
        active_tags[tid] = {"tag_idx": t_idx, "size_m": float(sizes[tid]), "corners": init_c}
        for gidx, P_init, pts in kept:
            if gidx in free_idx:
                tag_observations.append((gidx, t_idx, P_init, pts))
            else:
                tag_observations.append((gidx, t_idx, P_init, pts))

    # Keep only tags referenced by >=1 free submap (or update landmark if all fixed? Only optimize tags seen by >=1 free submap)
    free_seen_tags = {obs[1] for obs in tag_observations if obs[0] in free_idx}
    remap_t = {}
    tag_list = []
    for tid, info in sorted(active_tags.items(), key=lambda kv: kv[1]["tag_idx"]):
        if info["tag_idx"] in free_seen_tags:
            remap_t[info["tag_idx"]] = len(tag_list)
            tag_list.append({"tag_id": tid, "size_m": info["size_m"], "corners": info["corners"]})
    tag_observations = [(gidx, remap_t[ti], P_i, pts) for gidx, ti, P_i, pts in tag_observations if ti in remap_t]

    # Priors and point-to-plane overlap can mask a gauge or tangent-plane nullspace.
    # Require each moving submap to reach the gauge via measured, well-distributed
    # shared tags; continuity alone is not independent geometric support.
    seen = {sm['global_idx']: set() for sm in all_submaps}
    for submap, tag, _, _ in tag_observations:
        seen[submap].add(tag)
    reached = {sm['global_idx'] for sm in all_submaps if sm['fixed']}
    while True:
        supported_tags = set().union(*(seen[g] for g in reached))
        added = set()
        for g in seen.keys() - reached:
            shared = supported_tags & seen[g]
            if len(shared) < 3:
                continue
            centers = np.array([tag_list[t]['corners'].mean(axis=0) for t in sorted(shared)])
            singular = np.linalg.svd(centers - centers.mean(axis=0), compute_uv=False)
            if singular[1] >= max(0.01, 0.02 * singular[0]):
                added.add(g)
        if not added:
            break
        reached.update(added)

    # Collect non-adjacent overlapping submap point-to-plane constraints
    overlap_constraints = []
    trees = {}
    for sm in all_submaps:
        if len(sm["cloud"]) >= 16:
            tr = cKDTree(sm["cloud"])
            nrm, surf, _ = _estimate_normals(sm["cloud"], tr, k=10)
            if int(np.count_nonzero(surf)) >= 8:
                trees[sm["global_idx"]] = (tr, sm["cloud"], nrm, surf)

    # Use AABBTree spatial index for O(N log N + k) submap overlap candidate pairs.
    submap_bounds = [
        (sm["bounds"][0], sm["bounds"][1]) if sm["bounds"] is not None else (sm["pivot"] + 1e9, sm["pivot"] - 1e9)
        for sm in all_submaps
    ]
    cand_pairs = AABBTree(submap_bounds).query_pairs(padding=0.15)
    for ia, ib in cand_pairs:
        a, b = all_submaps[ia], all_submaps[ib]
        if a["fixed"] and b["fixed"]:
            continue
        if a["session"] == b["session"] and a["segment"] == b["segment"] and abs(a["submap_idx"] - b["submap_idx"]) < 2:
            continue
        if a["bounds"] is None or b["bounds"] is None:
            continue
        # Ensure target submap has valid surface normals
        if b["global_idx"] not in trees and a["global_idx"] in trees:
            a, b = b, a
        if b["global_idx"] not in trees or len(a["cloud"]) < 16:
            continue
        tr_b, pts_b, nrm_b, surf_b = trees[b["global_idx"]]
        d, nn = tr_b.query(a["cloud"], k=1)
        ok = np.flatnonzero((d <= 0.08) & surf_b[nn])
        if len(ok) < 12:
            continue
        if len(ok) > 48:
            ok = ok[np.linspace(0, len(ok) - 1, 48, dtype=int)]
        overlap_constraints.append((a["global_idx"], b["global_idx"], a["cloud"][ok], pts_b[nn[ok]], nrm_b[nn[ok]]))

    # Adjacent intra-segment continuity constraints
    adj_constraints = []
    for name, sms in submaps_by_session.items():
        for sm0, sm1 in zip(sms[:-1], sms[1:]):
            if sm0["fixed"] and sm1["fixed"]:
                continue
            if sm0["segment"] != sm1["segment"]:
                continue
            mid = 0.5 * (sm0["cam_centers"][-1] + sm1["cam_centers"][0]) if (len(sm0["cam_centers"]) and len(sm1["cam_centers"])) else 0.5 * (sm0["pivot"] + sm1["pivot"])
            adj_constraints.append((sm0["global_idx"], sm1["global_idx"], mid))

    n_f = len(free_submaps)
    n_t = len(tag_list)
    n_vars = 6 * n_f + 12 * n_t

    if n_f == 0:
        return {
            "submap_corrections": existing_corrections or {},
            "landmarks": {},
            "metrics": {"submaps": len(all_submaps), "free_submaps": 0, "converged": False, "evaluations": 0, "reason": "no free submaps"},
        }

    # Build block sparsity pattern for fast trust-region least_squares
    n_reproj = 8 * len(tag_observations)
    n_metric = 6 * n_t
    n_icp = sum(len(oc[2]) for oc in overlap_constraints)
    n_adj = 6 * len(adj_constraints)
    n_prior = 6 * n_f
    total_rows = n_reproj + n_metric + n_icp + n_adj + n_prior

    sparsity = lil_matrix((total_rows, n_vars), dtype=int)
    row = 0
    for gidx, t_idx, _, _ in tag_observations:
        if gidx in free_idx:
            fi = free_idx[gidx]
            sparsity[row:row + 8, 6 * fi:6 * fi + 6] = 1
        tc = 6 * n_f + 12 * t_idx
        sparsity[row:row + 8, tc:tc + 12] = 1
        row += 8
    for t_idx in range(n_t):
        tc = 6 * n_f + 12 * t_idx
        sparsity[row:row + 6, tc:tc + 12] = 1
        row += 6
    for g1, g2, pa, _, _ in overlap_constraints:
        nr = len(pa)
        if g1 in free_idx:
            f1 = free_idx[g1]
            sparsity[row:row + nr, 6 * f1:6 * f1 + 6] = 1
        if g2 in free_idx:
            f2 = free_idx[g2]
            sparsity[row:row + nr, 6 * f2:6 * f2 + 6] = 1
        row += nr
    for g1, g2, _ in adj_constraints:
        if g1 in free_idx:
            f1 = free_idx[g1]
            sparsity[row:row + 6, 6 * f1:6 * f1 + 6] = 1
        if g2 in free_idx:
            f2 = free_idx[g2]
            sparsity[row:row + 6, 6 * f2:6 * f2 + 6] = 1
        row += 6
    for fi in range(n_f):
        sparsity[row:row + 6, 6 * fi:6 * fi + 6] = 1
        row += 6

    pivots = [sm["pivot"] for sm in all_submaps]
    zero_vec = np.zeros(6, dtype=float)
    edge_pairs = ((0, 1), (1, 2), (2, 3), (3, 0))
    diag_pairs = ((0, 2), (1, 3))
    grav_scale = np.array([
        1.0 / np.radians(0.4),
        1.0 / np.radians(3.5),
        1.0 / np.radians(0.4),
        1.0 / 0.25,
        1.0 / 0.25,
        1.0 / 0.25,
    ])
    rot_adj_scale = 1.0 / np.radians(0.6)

    def _residual(x: np.ndarray) -> np.ndarray:
        out = np.empty(total_rows, dtype=float)
        vecs = [x[6 * free_idx[g]:6 * free_idx[g] + 6] if g in free_idx else zero_vec for g in range(len(all_submaps))]
        r_idx = 0

        for gidx, t_idx, P_init, pts in tag_observations:
            tc = 6 * n_f + 12 * t_idx
            corners = x[tc:tc + 12].reshape(4, 3)
            loc = _inv_pivot_apply(vecs[gidx], pivots[gidx], corners)
            q = loc @ P_init[:, :3].T + P_init[:, 3]
            z = np.where(q[:, 2] > 0.05, q[:, 2], 0.05)
            pred = q[:, :2] / z[:, None]
            err = (pred - pts).ravel() / 1.5
            out[r_idx:r_idx + 8] = err
            r_idx += 8

        for t_idx, tinfo in enumerate(tag_list):
            tc = 6 * n_f + 12 * t_idx
            c = x[tc:tc + 12].reshape(4, 3)
            sz = tinfo["size_m"]
            dsz = sz * np.sqrt(2.0)
            errs = [
                (np.linalg.norm(c[a] - c[b]) - sz) / 0.002 for a, b in edge_pairs
            ] + [
                (np.linalg.norm(c[a] - c[b]) - dsz) / 0.003 for a, b in diag_pairs
            ]
            out[r_idx:r_idx + 6] = errs
            r_idx += 6

        for g1, g2, pa, pb, nb in overlap_constraints:
            pa_w = _pivot_apply(vecs[g1], pivots[g1], pa)
            pb_w = _pivot_apply(vecs[g2], pivots[g2], pb)
            R2 = Rotation.from_rotvec(vecs[g2][:3]).as_matrix()
            nb_w = nb @ R2.T
            p2p = np.sum((pa_w - pb_w) * nb_w, axis=1) / 0.015
            nr = len(pa)
            out[r_idx:r_idx + nr] = p2p
            r_idx += nr

        for g1, g2, mid in adj_constraints:
            m1 = _pivot_apply(vecs[g1], pivots[g1], mid[None, :])[0]
            m2 = _pivot_apply(vecs[g2], pivots[g2], mid[None, :])[0]
            R1 = Rotation.from_rotvec(vecs[g1][:3]).as_matrix()
            R2 = Rotation.from_rotvec(vecs[g2][:3]).as_matrix()
            rel_rot = Rotation.from_matrix(R1.T @ R2).as_rotvec() * rot_adj_scale
            out[r_idx:r_idx + 3] = (m2 - m1) / 0.015
            out[r_idx + 3:r_idx + 6] = rel_rot
            r_idx += 6

        for fi in range(n_f):
            out[r_idx:r_idx + 6] = x[6 * fi:6 * fi + 6] * grav_scale
            r_idx += 6

        return out

    x0 = np.zeros(n_vars, dtype=float)
    for t_idx, tinfo in enumerate(tag_list):
        tc = 6 * n_f + 12 * t_idx
        x0[tc:tc + 12] = tinfo["corners"].ravel()

    r0 = _residual(x0)
    if progress is not None:
        progress(1, 2, f"Bundle adjusting {len(free_submaps)} submaps & {len(tag_list)} tags")
    opt = least_squares(
        _residual, x0, jac_sparsity=sparsity.tocsr(),
        loss="soft_l1", f_scale=1.5, max_nfev=max_nfev,
        ftol=1e-7, xtol=1e-7, gtol=1e-7,
    )
    rf = opt.x

    def _eval_errors(r_vec: np.ndarray) -> tuple[float | None, float | None]:
        reproj = (r_vec[:n_reproj] * 1.5) if n_reproj else np.empty(0)
        icp_start = n_reproj + n_metric
        icp_r = (r_vec[icp_start:icp_start + n_icp] * 0.015) if n_icp else np.empty(0)
        rep = float(np.sqrt(np.mean(np.sum(reproj.reshape(-1, 2) ** 2, axis=1)))) if len(reproj) else None
        icp_val = float(np.sqrt(np.mean(icp_r ** 2))) if len(icp_r) else None
        return rep, icp_val

    init_rep, init_icp = _eval_errors(r0)
    fin_rep, fin_icp = _eval_errors(opt.fun)

    positive_depth = True
    for gidx, t_idx, P_init, _ in tag_observations:
        tc = 6 * n_f + 12 * t_idx
        vec = rf[6 * free_idx[gidx]:6 * free_idx[gidx] + 6] if gidx in free_idx else zero_vec
        loc = _inv_pivot_apply(vec, pivots[gidx], rf[tc:tc + 12].reshape(4, 3))
        positive_depth &= bool(np.all(loc @ P_init[2, :3] + P_init[2, 3] > 0.05))

    corrections = {}
    for sm in all_submaps:
        g = sm["global_idx"]
        if g in free_idx:
            fi = free_idx[g]
            M_delta = _pivot_se3(rf[6 * fi:6 * fi + 6], sm["pivot"])
        else:
            M_delta = np.eye(4, dtype=float)
        M_total = M_delta @ sm["M_existing"]
        corrections.setdefault(sm["session"], []).append({
            "segment": sm["segment"],
            "index_lo": sm["index_lo"],
            "index_hi": sm["index_hi"],
            "M": M_total.tolist(),
            "pivot_reference_m": sm["pivot"].tolist(),
        })

    landmarks = {}
    for t_idx, tinfo in enumerate(tag_list):
        tc = 6 * n_f + 12 * t_idx
        landmarks[str(tinfo["tag_id"])] = rf[tc:tc + 12].reshape(4, 3).tolist()

    return {
        "submap_corrections": corrections,
        "landmarks": landmarks,
        "metrics": {
            "submaps": len(all_submaps),
            "free_submaps": len(free_submaps),
            "active_tags": len(tag_list),
            "tag_observations": len(tag_observations),
            "overlap_pairs": len(overlap_constraints),
            "adjacent_links": len(adj_constraints),
            "unsupported_submaps": sorted(seen.keys() - reached),
            "positive_depth": positive_depth,
            "initial_reproj_rmse_px": init_rep,
            "final_reproj_rmse_px": fin_rep,
            "initial_icp_rmse_m": init_icp,
            "final_icp_rmse_m": fin_icp,
            "converged": bool(opt.success),
            "evaluations": int(opt.nfev),
        },
    }
