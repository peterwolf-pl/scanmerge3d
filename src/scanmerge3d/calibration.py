"""Per-capture lens distortion and RGB-to-depth extrinsic calibration profiles."""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np

PROFILE_REL = Path("calibration") / "profile.json"


def _validate_rigid(T: np.ndarray) -> np.ndarray:
    arr = np.asarray(T, dtype=float)
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        raise ValueError("Expected finite 4x4 SE(3) matrix")
    R = arr[:3, :3]
    if (
        not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
        or not np.allclose(R.T @ R, np.eye(3), atol=1e-3)
        or not np.isclose(np.linalg.det(R), 1.0, atol=1e-3)
    ):
        raise ValueError("Invalid rigid transform in calibration profile")
    return arr


def _validate_distortion(dist) -> list[float]:
    arr = np.asarray(dist, dtype=float).ravel()
    if arr.size not in (4, 5) or not np.isfinite(arr).all():
        raise ValueError("Distortion coefficients must have 4 or 5 finite entries (k1, k2, p1, p2[, k3])")
    vals = [float(x) for x in arr]
    if len(vals) == 4:
        vals.append(0.0)
    return vals


def normalize_profile(data: dict) -> dict:
    if data.get("schema_version") not in (None, 1):
        raise ValueError("Unsupported calibration profile schema")
    dist = _validate_distortion(data.get("distortion", [0.0, 0.0, 0.0, 0.0, 0.0]))
    T = _validate_rigid(data.get("T_rgb_depth", np.eye(4).tolist()))
    depth_scale = data.get("depth_scale", 1.0)
    if not np.isclose(float(depth_scale), 1.0, atol=1e-9):
        raise ValueError("Calibration profile must not rescale metric LiDAR depths")
    out = {
        "schema_version": 1,
        "distortion": dist,
        "T_rgb_depth": T.tolist(),
        "depth_scale": 1.0,
        "device_model": str(data.get("device_model", "")),
        "source": str(data.get("source", "manual")),
    }
    if data.get("reprojection_rmse_px") is not None:
        out["reprojection_rmse_px"] = float(data["reprojection_rmse_px"])
    return out


def load_calibration(capture_root: Path) -> dict | None:
    """Load `<capture>.scanmerge/calibration/profile.json` if present."""
    root = Path(capture_root)
    p = root / PROFILE_REL
    if p.is_symlink() or p.parent.is_symlink():
        raise ValueError("Calibration profile must not be a symlink")
    if not p.is_file():
        return None
    return normalize_profile(json.loads(p.read_text()))


def save_calibration(
    capture_root: Path,
    distortion,
    T_rgb_depth=None,
    device_model: str = "",
    source: str = "manual",
    reprojection_rmse_px: float | None = None,
) -> Path:
    """Save distortion and RGB-to-depth extrinsic profile inside `<capture>/calibration/profile.json`."""
    root = Path(capture_root)
    if not root.is_dir():
        raise ValueError("Capture directory does not exist")
    payload = normalize_profile({
        "schema_version": 1,
        "distortion": distortion,
        "T_rgb_depth": np.eye(4).tolist() if T_rgb_depth is None else T_rgb_depth,
        "depth_scale": 1.0,
        "device_model": device_model,
        "source": source,
        "reprojection_rmse_px": reprojection_rmse_px,
    })
    out = root / PROFILE_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("." + out.name + "-" + uuid4().hex)
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def has_distortion(profile: dict | None) -> bool:
    if not profile:
        return False
    return any(abs(float(c)) > 1e-12 for c in profile.get("distortion", ()))


def has_rgb_depth_offset(profile: dict | None) -> bool:
    if not profile:
        return False
    return not np.allclose(np.asarray(profile.get("T_rgb_depth", np.eye(4)), float), np.eye(4), atol=1e-9)


def undistort_pixels(points_xy: np.ndarray, K: np.ndarray, distortion) -> np.ndarray:
    """Map raw Brown-Conrady distorted pixel coordinates into ideal pinhole pixels for K."""
    pts = np.asarray(points_xy, dtype=float)
    shape = pts.shape
    if pts.size == 0:
        return pts.copy()
    flat = pts.reshape(-1, 1, 2)
    K_arr = np.asarray(K, dtype=float)
    dist = np.asarray(_validate_distortion(distortion), dtype=float)
    ideal = cv2.undistortPoints(flat, K_arr, dist, P=K_arr)
    return ideal.reshape(shape)


def distort_pixels(points_xy: np.ndarray, K: np.ndarray, distortion) -> np.ndarray:
    """Map ideal pinhole pixels forward through Brown-Conrady distortion (k1, k2, p1, p2, k3)."""
    pts = np.asarray(points_xy, dtype=float)
    shape = pts.shape
    if pts.size == 0:
        return pts.copy()
    flat = pts.reshape(-1, 2)
    K_arr = np.asarray(K, dtype=float)
    k1, k2, p1, p2, k3 = _validate_distortion(distortion)
    x = (flat[:, 0] - K_arr[0, 2]) / K_arr[0, 0]
    y = (flat[:, 1] - K_arr[1, 2]) / K_arr[1, 1]
    r2 = x * x + y * y
    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xy2 = 2.0 * x * y
    xd = x * radial + p1 * xy2 + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + p2 * xy2
    u = xd * K_arr[0, 0] + K_arr[0, 2]
    v = yd * K_arr[1, 1] + K_arr[1, 2]
    return np.column_stack([u, v]).reshape(shape)


def depth_intrinsics(K: np.ndarray, rgb_size: tuple[int, int], depth_size: tuple[int, int]) -> np.ndarray:
    """Scale RGB pinhole intrinsics to align with LiDAR depth raster pixel centers."""
    w_rgb, h_rgb = rgb_size
    dw, dh = depth_size
    sx, sy = dw / float(w_rgb), dh / float(h_rgb)
    K_arr = np.asarray(K, dtype=float)
    K_d = np.eye(3, dtype=float)
    K_d[0, 0] = K_arr[0, 0] * sx
    K_d[1, 1] = K_arr[1, 1] * sy
    K_d[0, 2] = (K_arr[0, 2] + 0.5) * sx - 0.5
    K_d[1, 2] = (K_arr[1, 2] + 0.5) * sy - 0.5
    return K_d


def undistort_image(
    image: np.ndarray,
    K: np.ndarray,
    distortion,
    map_cache: dict | None = None,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Undistort a raster image using cached OpenCV remap tables."""
    dist = tuple(_validate_distortion(distortion))
    if not any(abs(c) > 1e-12 for c in dist):
        return image
    h, w = image.shape[:2]
    K_arr = np.asarray(K, dtype=float)
    key = (w, h, tuple(np.round(K_arr.ravel(), 8)), tuple(round(c, 10) for c in dist))
    if map_cache is not None and key in map_cache:
        mapx, mapy = map_cache[key]
    else:
        mapx, mapy = cv2.initUndistortRectifyMap(
            K_arr, np.asarray(dist, dtype=float), None, K_arr, (w, h), cv2.CV_32FC1
        )
        if map_cache is not None:
            map_cache[key] = (mapx, mapy)
    return cv2.remap(image, mapx, mapy, interpolation=interpolation)


def calibrate_checkerboard(
    image_paths: list[Path],
    board_size: tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
) -> dict:
    """Estimate intrinsics and Brown-Conrady distortion from printed checkerboard photos."""
    cols, rows = int(board_size[0]), int(board_size[1])
    if cols < 3 or rows < 3 or square_size_m <= 0:
        raise ValueError("Invalid checkerboard geometry")
    objp = np.zeros((cols * rows, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)
    objpoints, imgpoints = [], []
    img_shape = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    for path in image_paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        if gray is None:
            continue
        if img_shape is None:
            img_shape = (gray.shape[1], gray.shape[0])
        elif img_shape != (gray.shape[1], gray.shape[0]):
            raise ValueError("All checkerboard images must have matching resolution")
        found, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if not found:
            continue
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(objp)
        imgpoints.append(refined)
    if len(objpoints) < 5 or img_shape is None:
        raise ValueError("Need at least 5 valid checkerboard views for calibration")
    rmse, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
    return {
        "intrinsics": K.tolist(),
        "distortion": _validate_distortion(dist.ravel()),
        "reprojection_rmse_px": float(rmse),
        "views_used": len(objpoints),
    }
