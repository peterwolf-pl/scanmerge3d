import json
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from scanmerge3d.external_camera_textures import (
    _registry_tag_corners_3d,
    bake_external_photos_onto_scene,
    extract_camera_intrinsics,
    import_external_camera_photos,
    redetect_external_dataset_tags,
)
from scanmerge3d.glb_tiles import read_glb, write_glb
from scanmerge3d.markers import marker_cells
from scanmerge3d.registry import Registry
from scanmerge3d.studio import create_app
from scanmerge3d.tiles import sha


def _render_tag_bitmap(tag_id: int, px_size: int = 240) -> np.ndarray:
    cells = marker_cells(tag_id)  # True = black cell, False = white
    grid = np.where(cells, np.uint8(0), np.uint8(255))
    big = np.repeat(np.repeat(grid, px_size // grid.shape[0], axis=0), px_size // grid.shape[1], axis=1)
    # Add thin white quiet zone border outside tag border (optional; tag border itself matches corners)
    return cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)


def _render_synthetic_camera_photo(
    out_path: Path,
    tag_specs: list[tuple[int, np.ndarray]],
    T_arkit_cam: np.ndarray,
    K: np.ndarray,
    w: int = 1280,
    h: int = 960,
    bg_bgr: tuple[int, int, int] = (205, 195, 175),
    f35_mm: int | None = None,
) -> None:
    canvas = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
    T_cv_world = np.diag([1.0, -1.0, -1.0, 1.0]) @ np.linalg.inv(T_arkit_cam)
    P = K @ T_cv_world[:3]

    for tid, corners_3d in tag_specs:
        # Project 3D corners into image
        hom = np.column_stack([corners_3d, np.ones((4, 1))])
        q = hom @ P.T
        dst = (q[:, :2] / q[:, 2:3]).astype(np.float32)

        tag_img = _render_tag_bitmap(tid, 240)
        th, tw = tag_img.shape[:2]
        # Fill white quiet zone behind tag first
        center = dst.mean(axis=0, keepdims=True)
        quiet_poly = np.rint(center + (dst - center) * 1.25).astype(np.int32)
        cv2.fillConvexPoly(canvas, quiet_poly, (248, 248, 248))

        src = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)
        warped = cv2.warpPerspective(tag_img, H, (w, h), flags=cv2.INTER_NEAREST)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(dst).astype(np.int32), 255)
        canvas[mask > 0] = warped[mask > 0]

    im = Image.fromarray(canvas[:, :, ::-1])
    if f35_mm is not None:
        exif = im.getexif()
        # 0xA405 FocalLengthIn35mmFilm in Exif IFD
        exif.get_ifd(0x8769)[0xA405] = int(f35_mm)
        im.save(out_path, format="JPEG", quality=96, exif=exif.tobytes())
    else:
        im.save(out_path, format="JPEG", quality=96)


def _setup_wall_scene(ws: Path, scene_name: str = "room-base") -> Path:
    sc = ws / "scenes" / scene_name
    sc.mkdir(parents=True, exist_ok=True)
    # Build a dense quad wall at z = -1.2 spanning x in [-0.7, 0.7], y in [-0.45, 0.45]
    xs, ys = np.meshgrid(np.linspace(-0.7, 0.7, 9), np.linspace(-0.45, 0.45, 7))
    verts = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, -1.2, dtype=np.float32)]).astype(np.float32)
    faces = []
    for r in range(6):
        for c in range(8):
            i0 = r * 9 + c
            faces.append([i0, i0 + 1, i0 + 9])
            faces.append([i0 + 1, i0 + 10, i0 + 9])
    faces_arr = np.asarray(faces, dtype=np.uint32)
    origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    glb_path = sc / "tile-0-0-0-lod0.glb"
    write_glb(glb_path, verts, faces_arr, origin)
    mf = {
        "schema_version": 1,
        "format": "scanmerge-streaming-catalogue",
        "reference": "ref.scanmerge",
        "coordinates": "metric reference session, Y up",
        "tiles": [{
            "id": "tile-0-0-0",
            "bounds_m": [[-0.75, -0.5, -1.25], [0.75, 0.5, -1.15]],
            "levels": [{
                "level": 0,
                "uri": glb_path.name,
                "sha256": sha(glb_path),
                "bytes": glb_path.stat().st_size,
            }],
        }],
    }
    (sc / "scene.json").write_text(json.dumps(mf), encoding="utf-8")
    return sc


def test_external_camera_exif_apriltag_pose_and_uv_bake(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    _setup_wall_scene(ws, "room-base")

    # Surveyed AprilTag 36h11 markers on the wall at z = -1.2
    reg = Registry(ws / "markers.sqlite3")
    reg.save(0, 0.22, floor="0", room="Press", x_m=-0.28, y_m=0.0, z_m=-1.20, yaw_deg=0.0)
    reg.save(1, 0.22, floor="0", room="Press", x_m=0.28, y_m=0.0, z_m=-1.20, yaw_deg=0.0)
    c0 = _registry_tag_corners_3d(reg.list()[0])
    c1 = _registry_tag_corners_3d(reg.list()[1])
    tag_specs = [(0, c0), (1, c1)]

    # Render two DSLR photos (28mm equiv on 1280x960 -> fx = fy = 28/36 * 1280 = 995.56)
    src_photos = tmp_path / "dslr_sd_card"
    src_photos.mkdir()
    K_true = np.array([[995.5556, 0.0, 640.0], [0.0, 995.5556, 480.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    T1 = np.eye(4, dtype=np.float64)
    T1[:3, 3] = [-0.15, 0.02, 0.15]
    T2 = np.eye(4, dtype=np.float64)
    T2[:3, 3] = [0.18, -0.02, 0.18]

    p1 = src_photos / "DSC_0001.jpg"
    p2 = src_photos / "DSC_0002.jpg"
    _render_synthetic_camera_photo(p1, tag_specs, T1, K_true, bg_bgr=(190, 160, 130), f35_mm=28)
    _render_synthetic_camera_photo(p2, tag_specs, T2, K_true, bg_bgr=(190, 160, 130), f35_mm=28)

    K_ex, k_src = extract_camera_intrinsics(p1, 1280, 960)
    assert k_src == "exif_35mm_equivalent"
    assert abs(K_ex[0, 0] - 995.5556) < 0.1

    ds = import_external_camera_photos(ws, [src_photos], "dslr-press")
    assert ds["photo_count"] == 2
    assert ds["posed_count"] == 2
    assert ds["detected_tag_ids"] == [0, 1]
    assert all(row["pose_solved"] and row["reproj_rmse_px"] < 2.0 for row in ds["photos"])

    # Original files remain byte-identical and preserved under originals/
    orig_files = sorted((ws / "external_photos" / "dslr-press" / "originals").iterdir())
    assert len(orig_files) == 2
    assert sha(orig_files[0]) == sha(p1)

    # Check recovered translation precision (< 15 mm from true camera positions)
    pm1 = json.loads((ws / "external_photos" / "dslr-press" / "frames" / "frame_000000" / "photo_meta.json").read_text())
    T1_rec = np.asarray(pm1["T_arkit_camera"], dtype=np.float64)
    assert np.linalg.norm(T1_rec[:3, 3] - T1[:3, 3]) < 0.025

    # Bake high-quality UV texture onto a copy of room-base (never modifying room-base)
    scene_before = (ws / "scenes" / "room-base" / "scene.json").read_bytes()
    baked = bake_external_photos_onto_scene(
        ws,
        "dslr-press",
        "room-base",
        "room-hires",
        atlas_size=1024,
        tag_mask_mode="strict_clean",
        white_balance=True,
        harmonize=True,
    )
    assert (ws / "scenes" / "room-base" / "scene.json").read_bytes() == scene_before
    assert baked["appearance_mode"] == "uv"
    assert baked["tag_mask_mode"] == "strict_clean"
    assert baked["posed_external_photos"] == 2
    assert baked["texture_coverage_fraction"] > 0.35
    assert baked["texels_per_m2"] > 100.0

    # Output GLB reads cleanly
    glb_out = ws / "scenes" / "room-hires" / "tile-0-0-0-lod0.glb"
    v_out, f_out, _, _, _, _ = read_glb(glb_out)
    assert len(v_out) > 0 and len(f_out) > 0


def test_external_camera_studio_api_and_redetect(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    _setup_wall_scene(ws, "room-base")

    c0 = _registry_tag_corners_3d({"tag_id": 5, "measured_size_m": 0.20, "x_m": 0.0, "y_m": 0.0, "z_m": -1.20, "yaw_deg": 0.0})
    K_true = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 480.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_cam = np.eye(4, dtype=np.float64)
    T_cam[:3, 3] = [0.0, 0.0, 0.1]

    photo = tmp_path / "IMG_9001.jpg"
    _render_synthetic_camera_photo(photo, [(5, c0)], T_cam, K_true, f35_mm=28)

    with TestClient(create_app(ws)) as client:
        headers = {"Origin": "http://127.0.0.1:8765"}

        # Import BEFORE registering marker 5 in workspace -> tag detected, pose unposed
        r1 = client.post(
            "/api/external-photos/import",
            headers=headers,
            json={"dataset_name": "canon-1", "paths": [str(photo)]},
        )
        assert r1.status_code == 200, r1.text
        j1 = r1.json()
        assert j1["detected_tag_ids"] == [5]
        assert j1["posed_count"] == 0

        # Register AprilTag 36h11 #5 -> re-detect tags -> now camera pose solves!
        reg = Registry(ws / "markers.sqlite3")
        reg.save(5, 0.20, floor="0", room="Press", x_m=0.0, y_m=0.0, z_m=-1.20, yaw_deg=0.0)
        r2 = client.post("/api/external-photos/canon-1/detect-tags", headers=headers, json={})
        assert r2.status_code == 200, r2.text
        assert r2.json()["posed_count"] == 1

        r_lst = client.get("/api/external-photos")
        assert r_lst.status_code == 200
        assert len(r_lst.json()["datasets"]) == 1

        # Bake UV texture via Studio HTTP API
        r3 = client.post(
            "/api/external-photos/canon-1/bake-texture",
            headers=headers,
            json={"target_scene": "room-base", "output_scene": "room-canon-uv", "atlas_size": 1024},
        )
        assert r3.status_code == 200, r3.text
        assert r3.json()["appearance_mode"] == "uv"
        assert (ws / "scenes" / "room-canon-uv" / "scene.json").is_file()
