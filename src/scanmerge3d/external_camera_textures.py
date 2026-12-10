"""Import photos from external cameras, detect AprilTag 36h11 markers, solve metric poses,
and bake high-quality occlusion-checked UV textures onto existing scenes.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from uuid import uuid4

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from .appearance import linear_rgb
from .capture import ARKIT_FROM_CV, extract as extract_capture_tags, projection
from .glb_tiles import read_glb, write_glb
from .markers import dictionary as apriltag36h11_dictionary
from .pointcloud import _raster
from .registry import Registry
from .spatial_index import AABBTree, index_frames_to_aabbs
from .tiles import atomic_json, sha, visible as tile_visible
from .uv_texture import (
    BoundedFrameCache,
    bake_atlas,
    build_uv_atlas,
    export_ktx2_texture,
    normalize_tag_mask_mode,
)

PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif"}
DATASET_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def _exif_float(val) -> float | None:
    if val is None:
        return None
    try:
        if hasattr(val, "numerator") and hasattr(val, "denominator"):
            return float(val.numerator) / float(val.denominator) if val.denominator else None
        if isinstance(val, (tuple, list)) and len(val) == 2:
            return float(val[0]) / float(val[1]) if val[1] else None
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def extract_camera_intrinsics(image_path: Path, width: int, height: int, *, fov_deg: float = 60.0) -> tuple[np.ndarray, str]:
    """Derive 3x3 metric pinhole intrinsics from EXIF metadata, or report honest FOV fallback."""
    cx, cy = 0.5 * float(width), 0.5 * float(height)
    long_side = float(max(width, height))
    focal_px = None
    source = "heuristic_fov_fallback"

    try:
        with Image.open(image_path) as im:
            exif = im.getexif()
            if exif:
                ifd = exif.get_ifd(ExifTags.IFD.Exif)
                f35 = _exif_float(ifd.get(0xA405))  # FocalLengthIn35mmFilm
                if f35 is not None and 8.0 <= f35 <= 400.0:
                    focal_px = (f35 / 36.0) * long_side
                    source = "exif_35mm_equivalent"
                else:
                    fl_mm = _exif_float(ifd.get(0x920A))  # FocalLength
                    fp_x = _exif_float(ifd.get(0xA20E))   # FocalPlaneXResolution
                    unit = int(ifd.get(0xA210) or 2)      # 2=inch, 3=cm, 4=mm
                    mm_per_unit = {2: 25.4, 3: 10.0, 4: 1.0}.get(unit)
                    if fl_mm and fp_x and mm_per_unit and fl_mm > 0 and fp_x > 0:
                        px_per_mm = fp_x / mm_per_unit
                        cand = fl_mm * px_per_mm
                        if 0.2 * long_side <= cand <= 10.0 * long_side:
                            focal_px = cand
                            source = "exif_focal_plane"
    except Exception:
        pass

    if focal_px is None:
        focal_px = (0.5 * long_side) / math.tan(0.5 * math.radians(max(15.0, min(120.0, fov_deg))))

    K = np.array(
        [
            [float(focal_px), 0.0, float(cx)],
            [0.0, float(focal_px), float(cy)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return K, source


def _decode_exif_oriented_bgr(src: Path, scratch_dir: Path) -> np.ndarray:
    """Decode any supported external camera photo cleanly in EXIF-up BGR layout."""
    suffix = src.suffix.lower()
    if suffix in (".heic", ".heif"):
        if sys.platform == "darwin" and Path("/usr/bin/sips").is_file():
            tmp_png = scratch_dir / f".sips-{uuid4().hex}.png"
            try:
                subprocess.run(
                    ["/usr/bin/sips", "-s", "format", "png", str(src), "--out", str(tmp_png)],
                    check=True,
                    capture_output=True,
                )
                with Image.open(tmp_png) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    arr = np.asarray(im, dtype=np.uint8)
                    return arr[:, :, ::-1].copy()
            finally:
                tmp_png.unlink(missing_ok=True)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(im, dtype=np.uint8)
        return arr[:, :, ::-1].copy()


def _detect_apriltags_36h11(bgr: np.ndarray) -> list[dict]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    detector = cv2.aruco.ArucoDetector(apriltag36h11_dictionary(), params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return []
    raw_ids = [int(x) for x in ids.ravel().tolist()]
    detections = []
    for xy, tid in zip(corners, raw_ids):
        # Keep only unambiguous single-instance detections per frame
        if raw_ids.count(tid) != 1:
            continue
        detections.append({
            "id": tid,
            "family": "tag36h11",
            "corners_px": np.asarray(xy.reshape(4, 2), dtype=float).tolist(),
        })
    detections.sort(key=lambda d: d["id"])
    return detections


def _registry_tag_corners_3d(entry: dict) -> np.ndarray | None:
    if any(entry.get(k) is None for k in ("x_m", "y_m", "z_m", "measured_size_m")):
        return None
    size_m = float(entry["measured_size_m"])
    half = 0.5 * size_m
    cx, cy, cz = float(entry["x_m"]), float(entry["y_m"]), float(entry["z_m"])
    yaw = math.radians(float(entry.get("yaw_deg") or 0.0))
    # Local tag X (right), Y (down in image -> -Y up in ARKit), Z (outward normal)
    right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)], dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    center = np.array([cx, cy, cz], dtype=np.float64)
    return np.array(
        [
            center - half * right + half * up,  # TL
            center + half * right + half * up,  # TR
            center + half * right - half * up,  # BR
            center - half * right - half * up,  # BL
        ],
        dtype=np.float64,
    )


def collect_reference_tags_3d(
    workspace_root: Path,
    *,
    reference_session: str | None = None,
    network: dict | None = None,
) -> dict[int, dict]:
    """Gather metric 3D AprilTag 36h11 corner coordinates in reference space."""
    root = Path(workspace_root)
    reg_db = Registry(root / "markers.sqlite3")
    reg_payload = reg_db.as_capture_registry()
    if not reg_payload["markers"] and (root / "measured-markers.json").is_file():
        reg_payload = json.loads((root / "measured-markers.json").read_text(encoding="utf-8"))

    tags_3d: dict[int, dict] = {}
    for m in reg_payload.get("markers", []):
        tid = int(m["tag_id"])
        c3 = _registry_tag_corners_3d(m)
        if c3 is not None:
            tags_3d[tid] = {
                "tag_id": tid,
                "size_m": float(m["measured_size_m"]),
                "corners_3d": c3,
                "source": "workspace_registry",
                "is_checkpoint": bool(m.get("is_checkpoint", False)),
            }

    def _ingest_session(cap_dir: Path, T_ref_sess: np.ndarray) -> None:
        if not reg_payload.get("markers") or not cap_dir.is_dir():
            return
        try:
            ext = extract_capture_tags(cap_dir, reg_payload)
        except Exception:
            return
        for tid_str, corners in (ext.get("corners") or {}).items():
            tid = int(tid_str)
            c_arr = np.asarray(corners, dtype=np.float64)
            c_ref = c_arr @ T_ref_sess[:3, :3].T + T_ref_sess[:3, 3]
            size_m = float(np.mean(np.linalg.norm(c_ref - np.roll(c_ref, 1, axis=0), axis=1)))
            tags_3d[tid] = {
                "tag_id": tid,
                "size_m": size_m,
                "corners_3d": c_ref,
                "source": f"capture:{cap_dir.name}",
                "is_checkpoint": False,
            }

    if network and network.get("T_reference_session"):
        for sess_name, mat in network["T_reference_session"].items():
            cap_dir = root / "captures" / sess_name
            _ingest_session(cap_dir, np.asarray(mat, dtype=np.float64))
    elif reference_session:
        _ingest_session(root / "captures" / reference_session, np.eye(4, dtype=np.float64))

    return tags_3d


def _solve_pose_from_tag_correspondences(
    detections: list[dict],
    tags_3d: dict[int, dict],
    K: np.ndarray,
    *,
    max_reproj_rmse_px: float = 8.0,
) -> tuple[np.ndarray | None, dict]:
    """Solve metric camera pose T_reference_camera from detected AprilTag 36h11 markers."""
    matched = [d for d in detections if int(d["id"]) in tags_3d and not tags_3d[int(d["id"])].get("is_checkpoint")]
    if not matched:
        return None, {"pose_solved": False, "matched_tag_ids": [], "reason": "No surveyed 3D AprilTag 36h11 matches"}

    obj_pts = np.vstack([tags_3d[int(d["id"])]["corners_3d"] for d in matched]).astype(np.float64)
    img_pts = np.vstack([np.asarray(d["corners_px"], dtype=np.float64) for d in matched]).astype(np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    rvec = None
    tvec = None
    solver_used = "iterative"

    if len(matched) == 1:
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        best_err = float("inf")
        if ok and rvecs:
            for rv_cand, tv_cand in zip(rvecs, tvecs):
                R_cand, _ = cv2.Rodrigues(rv_cand)
                if np.any((obj_pts @ R_cand.T + tv_cand.ravel())[:, 2] <= 0.08):
                    continue
                p2, _ = cv2.projectPoints(obj_pts, rv_cand, tv_cand, K, dist)
                e = float(np.sqrt(np.mean(np.sum((p2.reshape(-1, 2) - img_pts) ** 2, axis=1))))
                if e < best_err:
                    best_err = e
                    rvec, tvec = rv_cand, tv_cand
        if rvec is None:
            return None, {"pose_solved": False, "matched_tag_ids": [int(matched[0]["id"])], "reason": "Single-tag SQPNP failed"}
        ok_ref, rv_ref, tv_ref = cv2.solvePnP(
            obj_pts, img_pts, K, dist, rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok_ref:
            rvec, tvec = rv_ref, tv_ref
        solver_used = "sqpnp_single"
    else:
        if len(obj_pts) >= 6:
            ok, rv, tv, inliers = cv2.solvePnPRansac(
                obj_pts, img_pts, K, dist, iterationsCount=200, reprojectionError=6.0, flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok and inliers is not None and len(inliers) >= 4:
                idx = inliers.ravel()
                ok2, rv2, tv2 = cv2.solvePnP(
                    obj_pts[idx], img_pts[idx], K, dist, rvec=rv, tvec=tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
                )
                rvec, tvec = (rv2, tv2) if ok2 else (rv, tv)
                solver_used = "ransac_iterative"
        if rvec is None:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_SQPNP)
            solver_used = "sqpnp" if ok else "failed"
            if not ok:
                return None, {"pose_solved": False, "matched_tag_ids": [int(d["id"]) for d in matched], "reason": "PnP solver failed"}

    R_cv, _ = cv2.Rodrigues(rvec)
    T_cv_world = np.eye(4, dtype=np.float64)
    T_cv_world[:3, :3] = R_cv
    T_cv_world[:3, 3] = tvec.ravel()

    # Verify positive depth of all matched corners
    pts_cv = obj_pts @ R_cv.T + tvec.ravel()
    if np.any(pts_cv[:, 2] <= 0.08):
        return None, {
            "pose_solved": False,
            "matched_tag_ids": [int(d["id"]) for d in matched],
            "reason": "Matched AprilTag behind camera",
        }

    proj_2d, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    errs = np.linalg.norm(proj_2d.reshape(-1, 2) - img_pts, axis=1)
    rmse_px = float(np.sqrt(np.mean(errs ** 2)))
    if not math.isfinite(rmse_px) or rmse_px > float(max_reproj_rmse_px):
        return None, {
            "pose_solved": False,
            "matched_tag_ids": [int(d["id"]) for d in matched],
            "reproj_rmse_px": round(rmse_px, 3),
            "reason": f"PnP reprojection RMSE {rmse_px:.2f} px exceeds {max_reproj_rmse_px:.1f} px",
        }

    # OpenCV camera -> ARKit world pose: P = K @ (ARKIT_FROM_CV @ inv(T_arkit))[:3] == K @ T_cv_world[:3]
    T_arkit_camera = np.linalg.inv(T_cv_world) @ ARKIT_FROM_CV
    return T_arkit_camera, {
        "pose_solved": True,
        "solver": solver_used,
        "matched_tag_ids": [int(d["id"]) for d in matched],
        "reproj_rmse_px": round(rmse_px, 3),
    }


def _gather_image_files(paths: list[str | Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if p.is_symlink() or not p.exists():
            continue
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and not child.is_symlink() and child.suffix.lower() in PHOTO_EXTENSIONS:
                    if child not in seen:
                        seen.add(child)
                        found.append(child)
        elif p.is_file() and p.suffix.lower() in PHOTO_EXTENSIONS:
            if p not in seen:
                seen.add(p)
                found.append(p)
    return found


def import_external_camera_photos(
    workspace_root: Path,
    source_paths: list[str | Path],
    dataset_name: str,
    *,
    reference_session: str | None = None,
    network: dict | None = None,
    fov_deg: float = 60.0,
    max_reproj_rmse_px: float = 8.0,
) -> dict:
    """Copy external photos non-destructively, detect AprilTag 36h11 markers, and solve metric poses."""
    clean_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", dataset_name.strip()).strip(".-")
    if not DATASET_NAME_RE.fullmatch(clean_name):
        raise ValueError("Invalid external photo dataset name")
    files = _gather_image_files(source_paths)
    if not files:
        raise ValueError("No supported camera images (.jpg/.png/.tif/.heic) found in selection")

    root = Path(workspace_root).resolve()
    out_dir = root / "external_photos" / clean_name
    if out_dir.exists():
        raise ValueError(f"External photo dataset '{clean_name}' already exists; choose a new dataset name")

    tags_3d = collect_reference_tags_3d(root, reference_session=reference_session, network=network)

    stage = out_dir.parent / f".{clean_name}-{uuid4().hex}"
    orig_dir = stage / "originals"
    frames_dir = stage / "frames"
    orig_dir.mkdir(parents=True)
    frames_dir.mkdir(parents=True)

    photo_records = []
    all_detected_ids: set[int] = set()
    posed_count = 0

    try:
        for idx, src in enumerate(files):
            orig_name = f"{idx:04d}_{src.name}"
            orig_dst = orig_dir / orig_name
            shutil.copyfile(src, orig_dst)
            orig_sha = sha(orig_dst)

            bgr = _decode_exif_oriented_bgr(orig_dst, stage)
            h, w = bgr.shape[:2]
            if min(h, w) < 16:
                raise ValueError(f"Image too small: {src.name}")

            K, intrinsics_src = extract_camera_intrinsics(orig_dst, w, h, fov_deg=fov_deg)
            detections = _detect_apriltags_36h11(bgr)
            for d in detections:
                all_detected_ids.add(int(d["id"]))

            T_cam, pose_info = _solve_pose_from_tag_correspondences(
                detections, tags_3d, K, max_reproj_rmse_px=max_reproj_rmse_px,
            )
            if T_cam is not None:
                posed_count += 1

            fr_dir = frames_dir / f"frame_{idx:06d}"
            fr_dir.mkdir()
            rgb_path = fr_dir / "rgb.jpg"
            cv2.imwrite(str(rgb_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 97])

            # Sharpness metric consistent with native Studio quality diagnostics
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            atomic_json(fr_dir / "apriltags.json", {
                "family": "tag36h11",
                "image_width": int(w),
                "image_height": int(h),
                "detections": detections,
            })
            atomic_json(fr_dir / "photo_meta.json", {
                "index": idx,
                "original_file": orig_name,
                "original_sha256": orig_sha,
                "rgb_width": int(w),
                "rgb_height": int(h),
                "intrinsics": K.tolist(),
                "intrinsics_source": intrinsics_src,
                "T_arkit_camera": T_cam.tolist() if T_cam is not None else None,
                "sharpness": round(sharpness, 2),
                "detections": detections,
                "pose_info": pose_info,
            })
            photo_records.append({
                "frame": fr_dir.name,
                "original_file": orig_name,
                "rgb_width": int(w),
                "rgb_height": int(h),
                "intrinsics_source": intrinsics_src,
                "detected_tag_ids": [int(d["id"]) for d in detections],
                "sharpness": round(sharpness, 2),
                **pose_info,
            })

        manifest = {
            "schema_version": 1,
            "dataset": clean_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "reference_session": reference_session,
            "photo_count": len(photo_records),
            "posed_count": posed_count,
            "detected_tag_ids": sorted(all_detected_ids),
            "available_3d_tag_ids": sorted(tags_3d.keys()),
            "photos": photo_records,
        }
        atomic_json(stage / "dataset.json", manifest)
        stage.rename(out_dir)
        return manifest
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def redetect_external_dataset_tags(
    workspace_root: Path,
    dataset_name: str,
    *,
    reference_session: str | None = None,
    network: dict | None = None,
    max_reproj_rmse_px: float = 8.0,
) -> dict:
    """Re-evaluate AprilTag 36h11 detections and 3D PnP poses against updated workspace markers/captures."""
    root = Path(workspace_root).resolve()
    ds_dir = root / "external_photos" / dataset_name
    if ds_dir.is_symlink() or not (ds_dir / "dataset.json").is_file():
        raise ValueError(f"External photo dataset '{dataset_name}' not found")

    tags_3d = collect_reference_tags_3d(root, reference_session=reference_session, network=network)
    old_mf = json.loads((ds_dir / "dataset.json").read_text(encoding="utf-8"))
    photo_records = []
    all_detected_ids: set[int] = set()
    posed_count = 0

    for fr_dir in sorted((ds_dir / "frames").iterdir()):
        meta_path = fr_dir / "photo_meta.json"
        if not fr_dir.is_dir() or not meta_path.is_file():
            continue
        pm = json.loads(meta_path.read_text(encoding="utf-8"))
        bgr = cv2.imread(str(fr_dir / "rgb.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            continue
        detections = _detect_apriltags_36h11(bgr)
        for d in detections:
            all_detected_ids.add(int(d["id"]))
        K = np.asarray(pm["intrinsics"], dtype=np.float64)
        T_cam, pose_info = _solve_pose_from_tag_correspondences(
            detections, tags_3d, K, max_reproj_rmse_px=max_reproj_rmse_px,
        )
        if T_cam is not None:
            posed_count += 1
        pm["detections"] = detections
        pm["T_arkit_camera"] = T_cam.tolist() if T_cam is not None else None
        pm["pose_info"] = pose_info
        atomic_json(fr_dir / "apriltags.json", {
            "family": "tag36h11",
            "image_width": int(pm["rgb_width"]),
            "image_height": int(pm["rgb_height"]),
            "detections": detections,
        })
        atomic_json(meta_path, pm)
        photo_records.append({
            "frame": fr_dir.name,
            "original_file": pm["original_file"],
            "rgb_width": pm["rgb_width"],
            "rgb_height": pm["rgb_height"],
            "intrinsics_source": pm["intrinsics_source"],
            "detected_tag_ids": [int(d["id"]) for d in detections],
            "sharpness": pm.get("sharpness"),
            **pose_info,
        })

    manifest = {
        **old_mf,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "reference_session": reference_session or old_mf.get("reference_session"),
        "photo_count": len(photo_records),
        "posed_count": posed_count,
        "detected_tag_ids": sorted(all_detected_ids),
        "available_3d_tag_ids": sorted(tags_3d.keys()),
        "photos": photo_records,
    }
    atomic_json(ds_dir / "dataset.json", manifest)
    return manifest


def _render_scene_depth_for_camera(
    vertices: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    T_arkit_camera: np.ndarray,
    rgb_w: int,
    rgb_h: int,
    *,
    max_depth_dim: int = 480,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize world-space scene triangles into a conservative metric Z-buffer depth map."""
    scale = min(1.0, float(max_depth_dim) / float(max(rgb_w, rgb_h)))
    dw = max(32, int(round(rgb_w * scale)))
    dh = max(32, int(round(rgb_h * scale)))
    sx, sy = dw / float(rgb_w), dh / float(rgb_h)

    P = projection(K, T_arkit_camera)
    q = vertices @ P[:, :3].T + P[:, 3]
    z_v = q[:, 2]

    tri_z = z_v[faces]
    valid_tri = np.all(tri_z > 0.12, axis=1) & np.all(np.isfinite(tri_z), axis=1)
    zbuf = np.full((dh, dw), np.inf, dtype=np.float32)
    if not np.any(valid_tri):
        return zbuf, np.zeros((dh, dw), dtype=np.uint8)

    # Project vertices once cleanly
    uv_v = np.zeros((len(vertices), 2), dtype=np.float64)
    pos = z_v > 0.05
    uv_v[pos, 0] = (q[pos, 0] / z_v[pos]) * sx
    uv_v[pos, 1] = (q[pos, 1] / z_v[pos]) * sy

    f_vis = faces[valid_tri]
    uv_t = uv_v[f_vis]  # (M, 3, 2)
    z_t = z_v[f_vis]    # (M, 3)

    x_min = np.floor(uv_t[:, :, 0].min(axis=1)).astype(np.int32)
    x_max = np.ceil(uv_t[:, :, 0].max(axis=1)).astype(np.int32)
    y_min = np.floor(uv_t[:, :, 1].min(axis=1)).astype(np.int32)
    y_max = np.ceil(uv_t[:, :, 1].max(axis=1)).astype(np.int32)

    in_img = (x_max >= 0) & (x_min < dw) & (y_max >= 0) & (y_min < dh)
    f_idx = np.flatnonzero(in_img)
    if not len(f_idx):
        return zbuf, np.zeros((dh, dw), dtype=np.uint8)

    # Vectorized vertex + midpoint splatting for tiny sub-pixel / small triangles,
    # exact barycentric rasterization for medium/large triangles (exact wall occlusion)
    spans = (x_max[f_idx] - x_min[f_idx] + 1) * (y_max[f_idx] - y_min[f_idx] + 1)
    small = f_idx[spans <= 9]
    if len(small):
        # Vertices + triangle centroid
        pts_u = np.concatenate([uv_t[small, :, 0].ravel(), uv_t[small, :, 0].mean(axis=1)])
        pts_v = np.concatenate([uv_t[small, :, 1].ravel(), uv_t[small, :, 1].mean(axis=1)])
        pts_z = np.concatenate([z_t[small].ravel(), z_t[small].mean(axis=1)]).astype(np.float32)
        iu = np.rint(pts_u).astype(np.int32)
        iv = np.rint(pts_v).astype(np.int32)
        m = (iu >= 0) & (iu < dw) & (iv >= 0) & (iv < dh)
        np.minimum.at(zbuf, (iv[m], iu[m]), pts_z[m])

    large = f_idx[spans > 9]
    for ti in large:
        ax, ay = uv_t[ti, 0]
        bx, by = uv_t[ti, 1]
        cx, cy = uv_t[ti, 2]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-6:
            continue
        x0 = max(0, int(x_min[ti]))
        x1 = min(dw - 1, int(x_max[ti]))
        y0 = max(0, int(y_min[ti]))
        y1 = min(dh - 1, int(y_max[ti]))
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float64)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float64)[:, None]
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / denom
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        zt = (w0 * z_t[ti, 0] + w1 * z_t[ti, 1] + w2 * z_t[ti, 2]).astype(np.float32)
        sub = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        zbuf[y0 : y1 + 1, x0 : x1 + 1] = np.where(inside & (zt < sub), zt, sub)

    valid_d = np.isfinite(zbuf) & (zbuf > 0.12) & (zbuf <= 25.0)
    depth_out = np.where(valid_d, zbuf, 0.0).astype(np.float32)
    conf_out = np.where(valid_d, np.uint8(2), np.uint8(0)).astype(np.uint8)
    return depth_out, conf_out


def bake_external_photos_onto_scene(
    workspace_root: Path,
    dataset_name: str,
    target_scene_name: str,
    output_scene_name: str,
    *,
    atlas_size: int = 2048,
    block_size: int = 256,
    tag_mask_mode: str = "prefer_clean",
    white_balance: bool = True,
    harmonize: bool = True,
    multi_band: bool = False,
    compress_ktx2: bool = False,
    depth_tolerance_m: float = 0.08,
) -> dict:
    """Bake occlusion-checked high-quality UV textures from posed external camera photos onto a scene copy."""
    root = Path(workspace_root).resolve()
    ds_dir = root / "external_photos" / dataset_name
    if ds_dir.is_symlink() or not (ds_dir / "dataset.json").is_file():
        raise ValueError(f"External photo dataset '{dataset_name}' not found")
    src_scene = root / "scenes" / target_scene_name
    if src_scene.is_symlink() or not (src_scene / "scene.json").is_file():
        raise ValueError(f"Target scene '{target_scene_name}' not found")
    out_clean = re.sub(r"[^A-Za-z0-9_.-]+", "-", output_scene_name.strip()).strip(".-")
    if not DATASET_NAME_RE.fullmatch(out_clean):
        raise ValueError("Invalid output scene name")
    out_scene = root / "scenes" / out_clean
    if out_scene.exists():
        raise ValueError(f"Output scene '{out_clean}' already exists; choose a new scene name")

    eff_mask = normalize_tag_mask_mode(tag_mask_mode)
    src_manifest = json.loads((src_scene / "scene.json").read_text(encoding="utf-8"))

    # Load entire target scene geometry so cross-tile occlusion is accurate
    tile_meshes = []
    all_v_world, all_f_global = [], []
    v_off = 0
    for t in src_manifest.get("tiles", []):
        levels = t.get("levels", [])
        picked = next((l for l in levels if l.get("level") == 0), levels[0] if levels else None)
        if picked is None:
            continue
        v_loc, f_loc, origin, _, _, _ = read_glb(src_scene / picked["uri"])
        vw = v_loc.astype(np.float64) + np.asarray(origin, dtype=np.float64)[None, :]
        tile_meshes.append((t, vw, f_loc.astype(np.int32), np.asarray(origin, dtype=np.float64)))
        all_v_world.append(vw)
        all_f_global.append(f_loc.astype(np.int32) + v_off)
        v_off += len(vw)

    if not tile_meshes:
        raise ValueError("Target scene has no tile meshes to texture")

    scene_verts = np.vstack(all_v_world)
    scene_faces = np.vstack(all_f_global)

    # Prepare posed external frames with synthetic Z-buffer occlusion maps
    frames = []
    for fr_dir in sorted((ds_dir / "frames").iterdir()):
        meta_path = fr_dir / "photo_meta.json"
        if not fr_dir.is_dir() or not meta_path.is_file():
            continue
        pm = json.loads(meta_path.read_text(encoding="utf-8"))
        T_raw = pm.get("T_arkit_camera")
        if T_raw is None:
            continue
        T_cam = np.asarray(T_raw, dtype=np.float64)
        K = np.asarray(pm["intrinsics"], dtype=np.float64)
        w, h = int(pm["rgb_width"]), int(pm["rgb_height"])
        P = projection(K, T_cam)
        depth_m, conf_u8 = _render_scene_depth_for_camera(scene_verts, scene_faces, K, T_cam, w, h)
        if not np.any(conf_u8 >= 2):
            continue
        d_path = fr_dir / "synth_depth.f32le"
        c_path = fr_dir / "synth_conf.u8"
        d_path.write_bytes(depth_m.tobytes())
        c_path.write_bytes(conf_u8.tobytes())
        frame_meta = {
            "depth": {"file": "synth_depth.f32le", "width": int(depth_m.shape[1]), "height": int(depth_m.shape[0]), "bytes_per_pixel": 4},
            "confidence": {"file": "synth_conf.u8", "width": int(conf_u8.shape[1]), "height": int(conf_u8.shape[0]), "bytes_per_pixel": 1},
            "quality": {"sharpness": float(pm.get("sharpness") or 18.0)},
            "intrinsics": K.tolist(),
        }
        frames.append((fr_dir, frame_meta, K, T_cam, P, w, h, None))

    if not frames:
        raise ValueError("No external camera photos have solved AprilTag 36h11 poses viewing this scene")

    # Index external camera frustums against tile AABBs
    mesh_aabbs = [(np.asarray(t["bounds_m"][0], float), np.asarray(t["bounds_m"][1], float)) for t, _, _, _ in tile_meshes]
    tile_frames_idx = index_frames_to_aabbs(frames, mesh_aabbs, depth_tolerance_m, tile_visible)

    def _load_ext(folder: Path, m: dict, w: int, h: int, _snaps):
        hit = frame_cache.get(folder)
        if hit is not None:
            return hit
        bgr = cv2.imread(str(folder / "rgb.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None or bgr.shape[:2] != (h, w):
            raise ValueError("External RGB image dimension mismatch")
        dm = m["depth"]
        cm = m["confidence"]
        d = np.fromfile(folder / dm["file"], dtype="<f4").reshape(int(dm["height"]), int(dm["width"]))
        c = np.fromfile(folder / cm["file"], dtype="u1").reshape(int(cm["height"]), int(cm["width"]))
        val = (d, c, bgr[:, :, ::-1])
        frame_cache.put(folder, val)
        return val

    stage = out_scene.parent / f".{out_clean}-{uuid4().hex}"
    stage.mkdir(parents=True)
    frame_cache = BoundedFrameCache(max_items=16, max_bytes=512 * 1024 * 1024)
    out_tiles = []
    tot_obs = tot_area_texels = 0
    tot_missing = 0
    tot_surface_m2 = 0.0

    try:
        for t_idx, (t_meta, vw, f_loc, origin) in enumerate(tile_meshes):
            ident = t_meta["id"]
            tile_frames = [frames[fi] for fi in tile_frames_idx[t_idx]]
            ov, of, ouvs = build_uv_atlas(vw, f_loc, atlas_size=int(atlas_size))
            png, stats = bake_atlas(
                ov,
                of,
                ouvs,
                tile_frames,
                tolerance=depth_tolerance_m,
                atlas_size=int(atlas_size),
                tag_mask_mode=eff_mask,
                block_size=int(block_size),
                harmonize=harmonize,
                white_balance=white_balance,
                multi_band=multi_band,
                validated_bounded_baking=True,
                allow_8192=(int(atlas_size) >= 8192),
                load_fn=_load_ext,
                visible_fn=tile_visible,
            )
            dest = stage / f"{ident}-lod0.glb"
            write_glb(dest, ov - origin[None, :], of, origin, uvs=ouvs, texture_png=png)
            rec = {
                "id": ident,
                "bounds_m": t_meta["bounds_m"],
                "levels": [{
                    "level": 0,
                    "uri": dest.name,
                    "bytes": dest.stat().st_size,
                    "sha256": sha(dest),
                    "vertices": int(len(ov)),
                    "triangles": int(len(of)),
                    "appearance": "uv",
                    "atlas_size": int(atlas_size),
                }],
                "texels_per_m2": stats["texels_per_m2"],
                "missing_coverage_fraction": stats["missing_coverage_fraction"],
                "colored_texels": stats["observed_texels"],
                "unobserved_texels": stats["unobserved_texels"],
            }
            if compress_ktx2:
                arch_png = stage / f"{ident}-archival.png"
                ktx2_path = stage / f"{ident}-visual.ktx2"
                rec["ktx2_status"] = export_ktx2_texture(png, ktx2_path, preserve_archival_png_path=arch_png)
            out_tiles.append(rec)

            tot_obs += int(stats["observed_texels"])
            tot_area_texels += int(stats["observed_texels"]) + int(stats["unobserved_texels"])
            tot_missing += int(stats["missing_coverage_texels"])
            tot_surface_m2 += float(stats["surface_area_m2"])

        cov = (float(tot_obs) / float(tot_area_texels)) if tot_area_texels > 0 else 0.0
        tex_density = (float(tot_obs) / tot_surface_m2) if tot_surface_m2 > 1e-9 else 0.0
        out_manifest = {
            **src_manifest,
            "appearance_mode": "uv",
            "tag_mask_mode": eff_mask,
            "atlas_size": int(atlas_size),
            "block_size": int(block_size),
            "source_scene": target_scene_name,
            "external_photo_dataset": dataset_name,
            "posed_external_photos": len(frames),
            "white_balance_applied": bool(white_balance),
            "multi_band_blending": bool(multi_band),
            "texture_coverage_fraction": round(cov, 4),
            "texels_per_m2": round(tex_density, 2),
            "missing_coverage_texels": int(tot_missing),
            "tiles": out_tiles,
        }
        atomic_json(stage / "scene.json", out_manifest)
        stage.rename(out_scene)
        return out_manifest
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
