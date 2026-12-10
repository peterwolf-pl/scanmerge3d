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
from scipy.spatial.transform import Rotation, Slerp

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


def _submap_from_folders(session_name: str, submap_idx: int, seg: str, grp: list[Path]) -> dict:
    return {
        "session": session_name,
        "submap_idx": submap_idx,
        "segment": seg,
        "start_frame": grp[0].name,
        "end_frame": grp[-1].name,
        "index_lo": int(FRAME.fullmatch(grp[0].name)[1]),
        "index_hi": int(FRAME.fullmatch(grp[-1].name)[1]),
        "folders": grp,
    }


def partition_submaps(
    capture_root: Path,
    frames_per_submap: int = 25,
    adaptive: bool = False,
    min_submap_frames: int = 6,
    max_submap_frames: int | None = None,
    motion_threshold_m: float = 1.2,
    rotation_threshold_deg: float = 35.0,
) -> list[dict]:
    """Split a capture chronologically into drift-free submaps respecting segment resets.

    When `adaptive=True`, dynamically triggers submap cuts on significant cumulative camera
    translation/rotation within `[min_submap_frames, max_submap_frames]`.
    """
    root = Path(capture_root)
    manifest = json.loads((root / "manifest.json").read_text())
    folders = frame_directories(root, manifest)
    if not folders:
        return []
    max_cap = max(min_submap_frames, int(max_submap_frames or max(frames_per_submap, min_submap_frames)))
    submaps: list[tuple[str, list[Path]]] = []
    cur: list[Path] = []
    cur_seg: str | None = None
    prev_T: np.ndarray | None = None
    cum_trans = 0.0
    cum_rot_deg = 0.0

    for f in folders:
        seg = f.parent.name if manifest.get("schema_version") == 2 else ""
        cut = False
        if cur and seg != cur_seg:
            cut = True
        elif cur and not adaptive and len(cur) >= frames_per_submap:
            cut = True
        elif cur and adaptive:
            try:
                fmeta = json.loads((f / "frame.json").read_text())
                T = np.asarray(fmeta["T_arkit_camera"], dtype=float)
                if prev_T is not None and T.shape == (4, 4):
                    cum_trans += float(np.linalg.norm(T[:3, 3] - prev_T[:3, 3]))
                    rel_R = prev_T[:3, :3].T @ T[:3, :3]
                    tr = np.clip((float(np.trace(rel_R)) - 1.0) * 0.5, -1.0, 1.0)
                    cum_rot_deg += float(np.degrees(np.arccos(tr)))
                prev_T = T
            except (OSError, ValueError, KeyError, TypeError):
                pass
            if len(cur) >= max_cap or (
                len(cur) >= min_submap_frames
                and (cum_trans >= motion_threshold_m or cum_rot_deg >= rotation_threshold_deg)
            ):
                cut = True

        if cut and cur_seg is not None:
            submaps.append((cur_seg, cur))
            cur = []
            cum_trans = 0.0
            cum_rot_deg = 0.0
            if adaptive and prev_T is not None:
                pass
        elif not cur and adaptive:
            try:
                prev_T = np.asarray(json.loads((f / "frame.json").read_text())["T_arkit_camera"], dtype=float)
            except (OSError, ValueError, KeyError, TypeError):
                prev_T = None

        cur_seg = seg
        cur.append(f)

    if cur and cur_seg is not None:
        submaps.append((cur_seg, cur))

    return [_submap_from_folders(root.name, k, seg, grp) for k, (seg, grp) in enumerate(submaps)]


def interpolate_submap_correction(
    entries: list[dict],
    segment: str,
    frame_index: int,
    transition_frames: int = 3,
) -> np.ndarray | None:
    """Smoothly blend SE(3) corrections across adjacent submaps in a continuous segment via SLERP."""
    if not entries:
        return None
    seg_entries = sorted(
        [e for e in entries if (not e.get("segment") or e.get("segment") == segment)],
        key=lambda e: int(e["index_lo"]),
    )
    match_idx = None
    for idx, entry in enumerate(seg_entries):
        if int(entry["index_lo"]) <= frame_index <= int(entry["index_hi"]):
            match_idx = idx
            break
    if match_idx is None:
        return None

    cur = seg_entries[match_idx]
    M_cur = metric_pose(cur["M"])
    tw = max(1, int(transition_frames))

    # Blend near upper boundary with next contiguous submap, or near lower boundary with previous.
    lo_cur, hi_cur = int(cur["index_lo"]), int(cur["index_hi"])
    if match_idx + 1 < len(seg_entries) and hi_cur - frame_index < tw:
        nxt = seg_entries[match_idx + 1]
        if int(nxt["index_lo"]) <= hi_cur + 2:
            gap = max(1, int(nxt["index_lo"]) - hi_cur)
            span = float(gap + 2 * tw)
            alpha = float(np.clip((frame_index - (hi_cur - tw)) / span, 0.0, 0.5))
            return _blend_se3(M_cur, metric_pose(nxt["M"]), alpha)
    if match_idx > 0 and frame_index - lo_cur < tw:
        prv = seg_entries[match_idx - 1]
        if int(prv["index_hi"]) >= lo_cur - 2:
            gap = max(1, lo_cur - int(prv["index_hi"]))
            span = float(gap + 2 * tw)
            alpha = float(np.clip(((lo_cur + tw) - frame_index) / span, 0.0, 0.5))
            return _blend_se3(M_cur, metric_pose(prv["M"]), alpha)

    return None if np.allclose(M_cur, np.eye(4), atol=1e-9) else M_cur


def _blend_se3(T0: np.ndarray, T1: np.ndarray, alpha: float) -> np.ndarray | None:
    if alpha <= 1e-6:
        return None if np.allclose(T0, np.eye(4), atol=1e-9) else T0
    rots = Rotation.from_matrix([T0[:3, :3], T1[:3, :3]])
    R_blend = Slerp([0.0, 1.0], rots)([alpha]).as_matrix()[0]
    t_blend = (1.0 - alpha) * T0[:3, 3] + alpha * T1[:3, 3]
    out = np.eye(4, dtype=float)
    out[:3, :3] = R_blend
    out[:3, 3] = t_blend
    return None if np.allclose(out, np.eye(4), atol=1e-9) else out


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
    max_nfev: int = 160,
    progress=None,
    adaptive_partition: bool = False,
    loss: str = "soft_l1",
    f_scale: float = 1.5,
    robust_tag_weight: float = 1.0,
    robust_icp_weight: float = 1.0,
    level: str = "session",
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
        if existing_corrections and name in existing_corrections:
            for entry in existing_corrections[name]:
                existing_map[(entry["segment"], int(entry["index_lo"]), int(entry["index_hi"]))] = metric_pose(entry["M"])
        cal = load_calibration(root)
        sms = partition_submaps(root, frames_per_submap=frames_per_submap, adaptive=adaptive_partition)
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

    # Collect non-adjacent overlapping submap point-to-plane & loop-closure constraints
    overlap_constraints = []
    loop_closure_links = []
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
        is_loop = (a["session"] != b["session"]) or abs(a["submap_idx"] - b["submap_idx"]) >= 3
        if is_loop:
            loop_closure_links.append({"a": f"{a['session']}:{a['submap_idx']}", "b": f"{b['session']}:{b['submap_idx']}", "inliers": int(len(ok))})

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

    # Require each moving submap to reach a fixed gauge anchor through shared tags,
    # surface overlap constraints, or adjacent segment continuity, with >=1 active tag.
    seen = {sm['global_idx']: set() for sm in all_submaps}
    for submap, tag, _, _ in tag_observations:
        seen[submap].add(tag)
    reached = {sm['global_idx'] for sm in all_submaps if sm['fixed']}
    if tag_list:
        sm_adj = {sm['global_idx']: set() for sm in all_submaps}
        tag_hosts: dict[int, list[int]] = {}
        for gidx, tids in seen.items():
            for t in tids:
                tag_hosts.setdefault(t, []).append(gidx)
        for hosts in tag_hosts.values():
            for ha, hb in itertools.combinations(hosts, 2):
                sm_adj[ha].add(hb)
                sm_adj[hb].add(ha)
        for g1, g2, _, _, _ in overlap_constraints:
            sm_adj[g1].add(g2)
            sm_adj[g2].add(g1)
        for g1, g2, _ in adj_constraints:
            sm_adj[g1].add(g2)
            sm_adj[g2].add(g1)
        queue = list(reached)
        while queue:
            cur = queue.pop()
            for nxt in sm_adj[cur]:
                if nxt not in reached:
                    reached.add(nxt)
                    queue.append(nxt)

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

    n_sm = len(all_submaps)
    pivots_arr = np.asarray([sm["pivot"] for sm in all_submaps], dtype=float)
    free_gidxs = np.array([sm["global_idx"] for sm in free_submaps], dtype=np.int32)
    grav_scale = np.array([
        1.0 / np.radians(0.4),
        1.0 / np.radians(3.5),
        1.0 / np.radians(0.4),
        1.0 / 0.25,
        1.0 / 0.25,
        1.0 / 0.25,
    ])
    rot_adj_scale = 1.0 / np.radians(0.6)
    tag_w_sqrt = float(np.sqrt(max(0.05, float(robust_tag_weight))))
    icp_w_sqrt = float(np.sqrt(max(0.05, float(robust_icp_weight))))

    if tag_observations:
        obs_g = np.array([o[0] for o in tag_observations], dtype=np.int32)
        obs_t = np.array([o[1] for o in tag_observations], dtype=np.int32)
        obs_P = np.stack([o[2] for o in tag_observations])
        obs_pts = np.stack([o[3] for o in tag_observations])
    else:
        obs_g = np.empty(0, dtype=np.int32)
        obs_t = np.empty(0, dtype=np.int32)
        obs_P = np.empty((0, 3, 4), dtype=float)
        obs_pts = np.empty((0, 4, 2), dtype=float)

    tag_sz = np.array([t["size_m"] for t in tag_list], dtype=float)
    tag_dsz = tag_sz * np.sqrt(2.0)

    if overlap_constraints:
        icp_g1 = np.concatenate([np.full(len(oc[2]), oc[0], dtype=np.int32) for oc in overlap_constraints])
        icp_g2 = np.concatenate([np.full(len(oc[2]), oc[1], dtype=np.int32) for oc in overlap_constraints])
        icp_pa = np.vstack([oc[2] for oc in overlap_constraints])
        icp_pb = np.vstack([oc[3] for oc in overlap_constraints])
        icp_nb = np.vstack([oc[4] for oc in overlap_constraints])
    else:
        icp_g1 = icp_g2 = np.empty(0, dtype=np.int32)
        icp_pa = icp_pb = icp_nb = np.empty((0, 3), dtype=float)

    if adj_constraints:
        adj_g1 = np.array([ac[0] for ac in adj_constraints], dtype=np.int32)
        adj_g2 = np.array([ac[1] for ac in adj_constraints], dtype=np.int32)
        adj_mid = np.stack([ac[2] for ac in adj_constraints])
    else:
        adj_g1 = adj_g2 = np.empty(0, dtype=np.int32)
        adj_mid = np.empty((0, 3), dtype=float)

    def _residual(x: np.ndarray) -> np.ndarray:
        out = np.empty(total_rows, dtype=float)
        vecs = np.zeros((n_sm, 6), dtype=float)
        if n_f:
            vecs[free_gidxs] = x[:6 * n_f].reshape(n_f, 6)
        R_all = Rotation.from_rotvec(vecs[:, :3]).as_matrix()
        t_all = vecs[:, 3:]
        r_idx = 0

        if len(obs_g):
            corners_t = x[6 * n_f:].reshape(n_t, 4, 3)
            c_obs = corners_t[obs_t]
            piv_o = pivots_arr[obs_g][:, None, :]
            t_o = t_all[obs_g][:, None, :]
            diff = c_obs - (piv_o + t_o)
            loc = np.einsum("mki,mij->mkj", diff, R_all[obs_g]) + piv_o
            q = np.einsum("mki,mji->mkj", loc, obs_P[:, :, :3]) + obs_P[:, None, :, 3]
            z = np.maximum(q[:, :, 2], 0.05)
            pred = q[:, :, :2] / z[:, :, None]
            out[r_idx:r_idx + n_reproj] = (tag_w_sqrt / 1.5) * (pred - obs_pts).ravel()
            r_idx += n_reproj

        if n_t:
            corners_t = x[6 * n_f:].reshape(n_t, 4, 3)
            e_len = np.linalg.norm(corners_t[:, [0, 1, 2, 3], :] - corners_t[:, [1, 2, 3, 0], :], axis=2)
            d_len = np.linalg.norm(corners_t[:, [0, 1], :] - corners_t[:, [2, 3], :], axis=2)
            out[r_idx:r_idx + n_metric] = np.hstack([
                (e_len - tag_sz[:, None]) / 0.002,
                (d_len - tag_dsz[:, None]) / 0.003,
            ]).ravel()
            r_idx += n_metric

        if len(icp_g1):
            pa_w = np.einsum("ni,nji->nj", icp_pa - pivots_arr[icp_g1], R_all[icp_g1]) + pivots_arr[icp_g1] + t_all[icp_g1]
            pb_w = np.einsum("ni,nji->nj", icp_pb - pivots_arr[icp_g2], R_all[icp_g2]) + pivots_arr[icp_g2] + t_all[icp_g2]
            nb_w = np.einsum("ni,nji->nj", icp_nb, R_all[icp_g2])
            out[r_idx:r_idx + n_icp] = (icp_w_sqrt / 0.015) * np.sum((pa_w - pb_w) * nb_w, axis=1)
            r_idx += n_icp

        if len(adj_g1):
            m1 = np.einsum("ni,nji->nj", adj_mid - pivots_arr[adj_g1], R_all[adj_g1]) + pivots_arr[adj_g1] + t_all[adj_g1]
            m2 = np.einsum("ni,nji->nj", adj_mid - pivots_arr[adj_g2], R_all[adj_g2]) + pivots_arr[adj_g2] + t_all[adj_g2]
            R_rel = np.einsum("nji,njk->nik", R_all[adj_g1], R_all[adj_g2])
            rel_rot = Rotation.from_matrix(R_rel).as_rotvec() * rot_adj_scale
            out[r_idx:r_idx + n_adj] = np.hstack([(m2 - m1) / 0.015, rel_rot]).ravel()
            r_idx += n_adj

        if n_f:
            out[r_idx:r_idx + n_prior] = (x[:6 * n_f].reshape(n_f, 6) * grav_scale).ravel()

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
        x_scale="jac", loss=loss, f_scale=float(f_scale), max_nfev=max_nfev,
        ftol=1e-7, xtol=1e-7, gtol=1e-7,
    )
    rf = opt.x
    pivots = [sm["pivot"] for sm in all_submaps]
    zero_vec = np.zeros(6, dtype=float)

    def _eval_errors(r_vec: np.ndarray) -> tuple[float | None, float | None]:
        tws = np.sqrt(max(0.05, float(robust_tag_weight)))
        iws = np.sqrt(max(0.05, float(robust_icp_weight)))
        reproj = (r_vec[:n_reproj] * 1.5 / tws) if n_reproj else np.empty(0)
        icp_start = n_reproj + n_metric
        icp_r = (r_vec[icp_start:icp_start + n_icp] * 0.015 / iws) if n_icp else np.empty(0)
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

    # Phase 6.1: Geometric uncertainty estimation & Hessian degeneracy check from opt.jac
    degeneracy_reasons = []
    if seen.keys() - reached:
        degeneracy_reasons.append("Unsupported submap(s) without non-collinear shared tag support")
    condition_number = None
    submap_uncertainties = []
    mean_trans_sigma_m = None
    mean_rot_sigma_deg = None
    if getattr(opt, "jac", None) is not None and n_vars <= 2500 and n_f > 0:
        J = opt.jac.toarray() if hasattr(opt.jac, "toarray") else np.asarray(opt.jac, float)
        H = J.T @ J
        H_sub = H[: 6 * n_f, : 6 * n_f]
        eigvals = np.linalg.eigvalsh(H_sub)
        sv_min = float(np.min(eigvals))
        sv_max = float(np.max(eigvals))
        condition_number = float(sv_max / max(sv_min, 1e-12))
        if sv_min < 1e-8 or condition_number > 1e10:
            degeneracy_reasons.append(f"Ill-conditioned pose Hessian (cond={condition_number:.2e}, eig_min={sv_min:.2e})")
        dof = max(1, len(opt.fun) - n_vars)
        sigma2 = float(np.sum(opt.fun ** 2) / dof)
        cov_diag = np.diag(np.linalg.pinv(H_sub + 1e-9 * np.eye(6 * n_f))) * max(1e-6, sigma2)
        t_sigmas = []
        r_sigmas = []
        for fi, sm in enumerate(free_submaps):
            b6 = np.maximum(0.0, cov_diag[6 * fi : 6 * fi + 6])
            r_deg = float(np.degrees(np.linalg.norm(np.sqrt(b6[:3]))))
            t_m = float(np.linalg.norm(np.sqrt(b6[3:])))
            r_sigmas.append(r_deg)
            t_sigmas.append(t_m)
            submap_uncertainties.append({
                "session": sm["session"],
                "segment": sm["segment"],
                "submap_idx": sm["submap_idx"],
                "translation_sigma_m": round(t_m, 5),
                "rotation_sigma_deg": round(r_deg, 4),
            })
        mean_trans_sigma_m = round(float(np.mean(t_sigmas)), 5) if t_sigmas else None
        mean_rot_sigma_deg = round(float(np.mean(r_sigmas)), 4) if r_sigmas else None

    return {
        "submap_corrections": corrections,
        "landmarks": landmarks,
        "metrics": {
            "level": level,
            "adaptive_partition": bool(adaptive_partition),
            "frames_per_submap": int(frames_per_submap),
            "submaps": len(all_submaps),
            "free_submaps": len(free_submaps),
            "active_tags": len(tag_list),
            "tag_observations": len(tag_observations),
            "overlap_pairs": len(overlap_constraints),
            "loop_closure_links": len(loop_closure_links),
            "adjacent_links": len(adj_constraints),
            "unsupported_submaps": sorted(seen.keys() - reached),
            "positive_depth": positive_depth,
            "degenerate": bool(degeneracy_reasons),
            "degeneracy_reasons": degeneracy_reasons,
            "condition_number": round(condition_number, 3) if condition_number is not None else None,
            "mean_translation_sigma_m": mean_trans_sigma_m,
            "mean_rotation_sigma_deg": mean_rot_sigma_deg,
            "submap_uncertainties": submap_uncertainties,
            "initial_reproj_rmse_px": init_rep,
            "final_reproj_rmse_px": fin_rep,
            "initial_icp_rmse_m": init_icp,
            "final_icp_rmse_m": fin_icp,
            "converged": bool(opt.success),
            "evaluations": int(opt.nfev),
        },
    }


def hierarchical_optimize_submaps(
    session_paths: dict[str, Path],
    initial_poses: dict[str, np.ndarray],
    registry: dict,
    reference: str,
    level: str = "building",
    hierarchy_metadata: dict[str, dict] | None = None,
    frames_per_submap: int = 25,
    adaptive_partition: bool = False,
    max_nfev: int = 80,
) -> dict:
    """Hierarchical bundle adjustment across submap, session, room, floor, and building levels."""
    valid_levels = ("submap", "session", "room", "floor", "building")
    if level not in valid_levels:
        raise ValueError(f"Unknown BA hierarchy level {level!r}; expected one of {valid_levels}")

    meta = hierarchy_metadata or {}
    stages: list[dict] = []
    seed_corrections: dict | None = None

    if level in ("submap", "session"):
        res = optimize_submaps(
            session_paths, initial_poses, registry, reference,
            frames_per_submap=frames_per_submap, adaptive_partition=adaptive_partition,
            max_nfev=max_nfev, level=level,
        )
        stages.append({"stage": level, "groups": [sorted(session_paths)], "metrics": res["metrics"]})
        res["metrics"]["hierarchy_stages"] = stages
        res["metrics"]["hierarchy_levels_executed"] = [level]
        return res

    executed: list[str] = []
    # Stage 1 (room): optimize multi-session or per-room clusters independently when >=1 room tag exists
    if level in ("room", "floor", "building"):
        room_groups: dict[str, list[str]] = {}
        for s in sorted(session_paths):
            rm = str(meta.get(s, {}).get("room") or "default_room")
            room_groups.setdefault(rm, []).append(s)
        acc_corr: dict = {}
        for rname, members in room_groups.items():
            grp_ref = reference if reference in members else members[0]
            sub_paths = {m: session_paths[m] for m in members}
            sub_poses = {m: initial_poses[m] for m in members}
            r_res = optimize_submaps(
                sub_paths, sub_poses, registry, grp_ref,
                frames_per_submap=frames_per_submap, adaptive_partition=adaptive_partition,
                max_nfev=max_nfev, level="room",
            )
            acc_corr.update(r_res["submap_corrections"])
            stages.append({"stage": f"room:{rname}", "groups": [members], "metrics": r_res["metrics"]})
        seed_corrections = acc_corr
        executed.append("room")

    # Stage 2 (floor): consolidate rooms within each floor
    if level in ("floor", "building"):
        floor_groups: dict[str, list[str]] = {}
        for s in sorted(session_paths):
            fl = str(meta.get(s, {}).get("floor") or "default_floor")
            floor_groups.setdefault(fl, []).append(s)
        acc_corr2: dict = {}
        for fname, members in floor_groups.items():
            grp_ref = reference if reference in members else members[0]
            sub_paths = {m: session_paths[m] for m in members}
            sub_poses = {m: initial_poses[m] for m in members}
            f_res = optimize_submaps(
                sub_paths, sub_poses, registry, grp_ref,
                existing_corrections=seed_corrections,
                frames_per_submap=frames_per_submap, adaptive_partition=adaptive_partition,
                max_nfev=max_nfev, level="floor",
            )
            acc_corr2.update(f_res["submap_corrections"])
            stages.append({"stage": f"floor:{fname}", "groups": [members], "metrics": f_res["metrics"]})
        seed_corrections = acc_corr2
        executed.append("floor")

    # Final consolidation across selected level
    final_res = optimize_submaps(
        session_paths, initial_poses, registry, reference,
        existing_corrections=seed_corrections,
        frames_per_submap=frames_per_submap, adaptive_partition=adaptive_partition,
        max_nfev=max_nfev, level=level,
    )
    final_metrics_snapshot = dict(final_res["metrics"])
    executed.append(level)
    stages.append({"stage": f"consolidate:{level}", "groups": [sorted(session_paths)], "metrics": final_metrics_snapshot})
    raw_reps = [s["metrics"].get("initial_reproj_rmse_px") for s in stages if s["metrics"].get("initial_reproj_rmse_px") is not None]
    raw_icps = [s["metrics"].get("initial_icp_rmse_m") for s in stages if s["metrics"].get("initial_icp_rmse_m") is not None]
    if raw_reps:
        final_res["metrics"]["initial_reproj_rmse_px"] = float(max(raw_reps))
    if raw_icps:
        final_res["metrics"]["initial_icp_rmse_m"] = float(max(raw_icps))
    final_res["metrics"]["hierarchy_stages"] = stages
    final_res["metrics"]["hierarchy_levels_executed"] = executed
    return final_res
