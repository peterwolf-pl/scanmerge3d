import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from scipy.spatial import cKDTree

from scanmerge3d.capture import projection
from scanmerge3d.estimator import estimate_reconstruction_workload
from scanmerge3d.fusion import Volume
from scanmerge3d.glb_tiles import read_mesh
from scanmerge3d.reconstruction_profiles import (
    PROFILE_PRESETS,
    resolve_reconstruction_profile,
    select_hardware_aware_profile,
)
from scanmerge3d.sparse_tsdf import SparseVolume
from scanmerge3d.spatial_index import (
    AABBTree,
    SpatialHashGrid3D,
    frustum_aabb,
    index_frames_to_aabbs,
    partition_by_room,
)
from scanmerge3d.studio import create_app
from scanmerge3d.tile_integrity import (
    check_boundary_consistency,
    validate_tile_ownership,
    weld_tile_seams,
)
from scanmerge3d.tiles import run as run_tiles, visible


def _make_wall_capture(root: Path, name: str = "wall.scanmerge", offset_x: float = 0.0, tag_id: int = 10, label: str = "Press Hall"):
    cap = root / "captures" / name
    seg = cap / "segment_000000"
    K = np.array([[160.0, 0.0, 63.5], [0.0, 160.0, 47.5], [0.0, 0.0, 1.0]], dtype=float)
    w_rgb, h_rgb = 128, 96
    w_d, h_d = 64, 48
    # Flat planar wall at z_world = -1.6 m, observed from 9 viewpoints (supports frame_step=4 preview profile)
    xs = np.linspace(-0.32, 0.32, 9).tolist()
    for i, cx in enumerate(xs):
        f = seg / f"frame_{i:08d}"
        f.mkdir(parents=True)
        T = np.eye(4)
        T[0, 3] = cx + offset_x
        T[1, 3] = 0.05 * ((i % 3) - 1)
        rgb = np.full((h_rgb, w_rgb, 3), 180, dtype=np.uint8)
        cv2.rectangle(rgb, (20, 20), (100, 70), (60, 140, 210), 2)
        cv2.imwrite(str(f / "rgb.jpg"), rgb)
        depth = np.full((h_d, w_d), 1.6, dtype="<f4")
        conf = np.full((h_d, w_d), 2, dtype=np.uint8)
        depth.tofile(f / "depth.f32le")
        conf.tofile(f / "confidence.u8")
        (f / "frame.json").write_text(json.dumps({
            "index": i,
            "timestamp_s": float(i + 1),
            "rgb_width": w_rgb,
            "rgb_height": h_rgb,
            "intrinsics": K.tolist(),
            "T_arkit_camera": T.tolist(),
            "depth": {"file": "depth.f32le", "width": w_d, "height": h_d, "bytes_per_pixel": 4},
            "confidence": {"file": "confidence.u8", "width": w_d, "height": h_d, "bytes_per_pixel": 1},
            "quality": {"mode": "adaptive", "sharpness": 24.0, "speed_m_s": 0.05, "angular_speed_deg_s": 2.0},
        }))
        (f / "apriltags.json").write_text(json.dumps({
            "schema_version": 1, "family": "tag36h11", "image_width": w_rgb, "image_height": h_rgb,
            "detections": [{"id": tag_id, "hamming": 0, "decision_margin": 55.0, "center_px": [64, 48], "corners_px": [[50, 34], [78, 34], [78, 62], [50, 62]]}],
        }))
    (cap / "manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "session_id": f"55555555-5555-5555-5555-{abs(hash(name)) % 10**12:012d}",
        "label": label,
        "lidar_enabled": True,
        "state": "complete",
        "frame_count": len(xs),
    }))
    return cap


def test_spatial_indexing_matches_exhaustive_zero_false_negatives():
    rng = np.random.default_rng(42)
    centers = rng.uniform(-5.0, 5.0, size=(40, 3))
    halfs = rng.uniform(0.2, 0.9, size=(40, 3))
    boxes = [(c - h, c + h) for c, h in zip(centers, halfs)]

    tree = AABBTree(boxes)
    got_pairs = set(tree.query_pairs(padding=0.15))
    expected_pairs = set()
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            lo_i, hi_i = boxes[i]
            lo_j, hi_j = boxes[j]
            if not (np.any(hi_i + 0.15 < lo_j) or np.any(hi_j + 0.15 < lo_i)):
                expected_pairs.add((i, j))
    assert got_pairs == expected_pairs

    # Verify frustum AABB indexing never misses any box flagged by visible()
    K = np.array([[220.0, 0.0, 128.0], [0.0, 220.0, 96.0], [0.0, 0.0, 1.0]])
    frames = []
    for fi in range(6):
        ang = 0.5 * fi
        T = np.eye(4)
        T[:3, :3] = [[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]]
        T[:3, 3] = [0.4 * fi - 1.0, 0.0, 1.5]
        P = projection(K, T)
        frames.append((Path("."), {}, K, T, P, 256, 192, None))

    indexed = index_frames_to_aabbs(frames, boxes, 0.12, visible)
    for bi, (lo, hi) in enumerate(boxes):
        exhaustive = [fi for fi, fr in enumerate(frames) if visible(fr[4], fr[5], fr[6], lo, hi, 0.12)]
        assert indexed[bi] == exhaustive

    grid = SpatialHashGrid3D(0.5)
    grid.insert_points(centers)
    hits = grid.query_box(centers[0] - 0.1, centers[0] + 0.1)
    assert 0 in hits
    rooms = partition_by_room([{"id": 1, "room": "A"}, {"id": 2, "room": "B"}, {"id": 3}])
    assert len(rooms["A"]) == 1 and len(rooms["_unassigned"]) == 1


def test_sparse_tsdf_matches_dense_reference_and_supports_out_of_core(tmp_path):
    cap = _make_wall_capture(tmp_path)
    bounds = [-0.8, -0.6, -1.9, 0.8, 0.6, -1.2]

    dense_dir = tmp_path / "tiles_dense"
    sparse_dir = tmp_path / "tiles_sparse"
    dense_res = run_tiles([cap], dense_dir, bounds, voxel=0.04, cells=64, halo=4, frame_step=1, backend="cpu")
    sparse_res = run_tiles([cap], sparse_dir, bounds, voxel=0.04, cells=64, halo=4, frame_step=1, backend="sparse", sparse_out_of_core=True)

    assert dense_res["backend"] == "cpu"
    assert sparse_res["backend"] == "sparse"
    assert dense_res["triangles"] > 0 and sparse_res["triangles"] > 0

    d_mesh = [t for t in dense_res["tiles"] if t["state"] == "mesh"][0]
    s_mesh = [t for t in sparse_res["tiles"] if t["state"] == "mesh"][0]
    vd, fd = read_mesh(dense_dir / d_mesh["uri"])
    vs, fs = read_mesh(sparse_dir / s_mesh["uri"])
    d_ds, _ = cKDTree(vd).query(vs, k=1)
    d_sd, _ = cKDTree(vs).query(vd, k=1)
    rmse = float(np.sqrt(np.mean(np.concatenate([d_ds, d_sd]) ** 2)))
    # Sparse must match dense surface within half a voxel (<= 20 mm at 40 mm voxel)
    assert rmse <= 0.02

    # Direct SparseVolume empty-space skipping + out-of-core block eviction telemetry
    K = np.array([[160.0, 0.0, 63.5], [0.0, 160.0, 47.5], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    depth = np.full((48, 64), 1.6, dtype=np.float32)
    conf = np.full((48, 64), 2, dtype=np.uint8)
    sv = SparseVolume(np.array([-1.0, -1.0, -3.0]), np.zeros(3, int), np.array([64, 64, 96]), voxel=0.04, block_size=8, max_blocks_in_memory=16, out_of_core=True)
    try:
        for _ in range(3):
            sv.integrate(depth, conf, K, T, (128, 96), min_confidence=2)
        tel = sv.telemetry()
        assert tel["skipped_empty_blocks"] > 0
        assert tel["sparsity_ratio"] < 0.75
        assert tel["spilled_events"] > 0
        sv_v, sv_f = sv.mesh(min_weight=2.0)
        assert len(sv_v) > 0 and len(sv_f) > 0
    finally:
        sv.close()


def test_reconstruction_profiles_estimator_and_tile_integrity(tmp_path):
    assert PROFILE_PRESETS["preview"]["voxel_mm"] == 50.0 and PROFILE_PRESETS["preview"]["tile_cells"] == 64 and PROFILE_PRESETS["preview"]["frame_step"] == 4
    assert PROFILE_PRESETS["standard"]["voxel_mm"] == 20.0 and PROFILE_PRESETS["standard"]["tile_cells"] == 96
    assert PROFILE_PRESETS["high"]["voxel_mm"] == 10.0 and PROFILE_PRESETS["high"]["halo_cells"] == 6 and PROFILE_PRESETS["high"]["atlas_size"] == 2048
    assert PROFILE_PRESETS["ultra"]["voxel_mm"] == 5.0 and PROFILE_PRESETS["ultra"]["tile_cells"] == 64 and PROFILE_PRESETS["ultra"]["halo_cells"] == 8 and PROFILE_PRESETS["ultra"]["atlas_size"] == 4096

    low_key, _ = select_hardware_aware_profile(hw={"ram_gib": 8.0, "metal_available": True})
    hi_key, _ = select_hardware_aware_profile(bounds_volume_m3=30.0, hw={"ram_gib": 32.0, "metal_available": True})
    assert low_key == "standard" and hi_key == "high"
    assert resolve_reconstruction_profile("custom", overrides={"voxel_mm": 15.0})["voxel_mm"] == 15.0

    # Multi-tile seam detection + welding + stale cache invalidation
    cap = _make_wall_capture(tmp_path)
    # Bounds across X=[-0.7, 0.7] with tiny tiles (8 cells @ 0.04m = 0.32m/tile) -> guaranteed >= 4 adjacent boundary tiles
    bounds = [-0.7, -0.5, -1.8, 0.7, 0.5, -1.35]
    tiles_dir = tmp_path / "tiles_multi"
    res = run_tiles([cap], tiles_dir, bounds, voxel=0.04, cells=8, halo=4, frame_step=1, backend="cpu", weld_seams=True)
    assert res["fingerprint_version"] == 2
    assert res["reconstruction_fingerprint"]
    assert all(t["ownership_valid"] for t in res["tiles"])
    assert res["boundary_consistency"]["checked_pairs"] >= 1
    assert res["boundary_consistency"]["seams_detected"] == 0

    # Inject a 15 mm seam shift on one tile PLY -> check_boundary_consistency detects it & weld_tile_seams repairs it
    mesh_tiles = [t for t in res["tiles"] if t["state"] == "mesh"]
    pair = res["boundary_consistency"]["pairs"][0]
    from scanmerge3d.fusion import write_mesh
    ta_rec = next(t for t in mesh_tiles if t["id"] == pair["a"])
    ply_target = tiles_dir / ta_rec["uri"]
    va, fa = read_mesh(ply_target)
    va_bad = va.copy()
    va_bad[:, pair["axis"]] += 0.015
    ply_target.unlink()
    write_mesh(ply_target, va_bad, fa)
    bad_chk = check_boundary_consistency(tiles_dir, seam_tolerance_m=0.01)
    assert bad_chk["seams_detected"] >= 1
    weld_res = weld_tile_seams(tiles_dir, tolerance_m=0.05)
    assert weld_res["welded_vertices"] > 0
    repaired_chk = check_boundary_consistency(tiles_dir, seam_tolerance_m=0.01)
    assert repaired_chk["seams_detected"] == 0

    # Stale cache invalidation when alignment changes
    from scanmerge3d.tiles import _verify_existing_tile
    import pytest
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        _verify_existing_tile(tiles_dir / ta_rec["id"], {k: ta_rec[k] for k in ("id", "lo", "hi", "halo_lo", "halo_hi")}, expected_fingerprint="stale-other-alignment")

    # Workload estimator returns calibrated values + warnings without inventing times
    est = estimate_reconstruction_workload(
        [cap], bounds, voxel_m=0.02, tile_cells=64, halo_cells=4, atlas_size=1024,
        tsdf_backend="sparse", limits={"max_tiles": 1},
    )
    assert est["estimated_tiles"] >= 2
    assert est["estimated_voxels"] > 0
    assert est["exceeds_limits"] is True
    assert est["warnings"]


def test_studio_phase5_profiles_estimator_and_operation_modes(tmp_path):
    _make_wall_capture(tmp_path, "press.scanmerge", label="Press Hall")
    with TestClient(create_app(tmp_path)) as client:
        profs = client.get("/api/reconstruction/profiles").json()
        assert "preview" in profs["presets"] and "auto_hardware" in profs["presets"]
        assert set(["full", "geometry_only", "texture_only", "selected_region", "selected_room", "incremental"]).issubset(profs["operation_modes"])

        est_r = client.post(
            "/api/reconstruct/estimate",
            headers={"origin": "http://127.0.0.1:8765"},
            json={"sessions": ["press.scanmerge"], "profile": "preview", "tsdf_backend": "sparse"},
        )
        assert est_r.status_code == 200
        est = est_r.json()
        assert est["estimated_voxels"] > 0 and est["estimated_tiles"] >= 1 and "duration" not in est

        # Geometry-only reconstruction with preview profile & sparse backend
        r1 = client.post(
            "/api/reconstruct",
            headers={"origin": "http://127.0.0.1:8765"},
            json={
                "sessions": ["press.scanmerge"],
                "scene_name": "press-geom",
                "profile": "preview",
                "operation_mode": "geometry_only",
                "tsdf_backend": "sparse",
                "bounds": [-0.8, -0.5, -1.8, 0.8, 0.5, -1.3],
            },
        )
        assert r1.status_code == 200
        j1 = r1.json()["id"]
        st1 = {}
        for _ in range(120):
            st1 = client.get(f"/api/jobs/{j1}").json()
            if st1["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert st1["state"] == "complete", st1
        assert st1["operation_mode"] == "geometry_only"
        assert st1["backend"] == "sparse"

        # Texture-only regeneration onto base_scene="press-geom" without re-running TSDF
        r2 = client.post(
            "/api/reconstruct",
            headers={"origin": "http://127.0.0.1:8765"},
            json={
                "sessions": ["press.scanmerge"],
                "scene_name": "press-tex",
                "profile": "preview",
                "operation_mode": "texture_only",
                "appearance_mode": "vertex",
                "base_scene": "press-geom",
            },
        )
        assert r2.status_code == 200
        j2 = r2.json()["id"]
        st2 = {}
        for _ in range(120):
            st2 = client.get(f"/api/jobs/{j2}").json()
            if st2["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert st2["state"] == "complete", st2
        assert st2["operation_mode"] == "texture_only"

        # Selected room auto-discovers session matching room label
        r3 = client.post(
            "/api/reconstruct",
            headers={"origin": "http://127.0.0.1:8765"},
            json={
                "scene_name": "press-room-only",
                "profile": "preview",
                "operation_mode": "selected_room",
                "room": "Press Hall",
                "colorize": False,
                "tsdf_backend": "cpu",
                "bounds": [-0.8, -0.5, -1.8, 0.8, 0.5, -1.3],
            },
        )
        assert r3.status_code == 200
        j3 = r3.json()["id"]
        st3 = {}
        for _ in range(120):
            st3 = client.get(f"/api/jobs/{j3}").json()
            if st3["state"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert st3["state"] == "complete", st3

        # CLI estimate check
        cli_out = subprocess.check_output(
            [
                sys.executable, "-m", "scanmerge3d", "estimate", str(tmp_path / "captures" / "press.scanmerge"),
                "--bounds", "-0.8", "-0.5", "-1.8", "0.8", "0.5", "-1.3",
                "--profile", "preview", "--backend", "sparse",
            ],
            text=True,
        )
        parsed = json.loads(cli_out)
        assert parsed["profile"]["voxel_mm"] == 50.0
        assert parsed["estimate"]["backend"] == "sparse"
