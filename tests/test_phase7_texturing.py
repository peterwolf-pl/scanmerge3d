import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from scanmerge3d.appearance import export as export_appearance
from scanmerge3d.capture import projection
from scanmerge3d.studio import create_app
from scanmerge3d.tiles import index_frames, run as run_tiles
from scanmerge3d.uv_texture import (
    VALID_BLOCK_SIZES,
    BakingCancelledError,
    BoundedFrameCache,
    bake_atlas,
    benchmark_uv_baking,
    build_uv_atlas,
    estimate_white_balance_gains,
    evaluate_metal_texturing,
    export_ktx2_texture,
    normalize_tag_mask_mode,
    schedule_atlas_config,
)
from test_tiles import fixture


def _plane_mesh_and_frames(tmp_path: Path):
    """Create a 2-triangle quad on z = -1.0 and 2 calibrated frames looking directly at it."""
    src = tmp_path / "cap.scanmerge"
    fixture(src)
    frames_dirs = sorted(src.glob("frame_*"))
    assert len(frames_dirs) == 2
    f0, f1 = frames_dirs

    # Make frame 0 bright red inside the tag box (center of quad) and frame 1 green everywhere EXCEPT left half off-tag
    img0 = np.full((64, 64, 3), (40, 40, 220), dtype=np.uint8)  # BGR -> vivid red
    cv2.imwrite(str(f0 / "rgb.jpg"), img0)
    # Put an AprilTag covering the entire central quad in frame 0
    (f0 / "apriltags.json").write_text(json.dumps({
        "schema_version": 1,
        "family": "tag36h11",
        "image_width": 64,
        "image_height": 64,
        "detections": [{"id": 7, "corners_px": [[6, 6], [58, 6], [58, 58], [6, 58]]}],
    }))

    # Make frame 1 cover ONLY with tag too, OR leave f1 unmasked for prefer_clean vs single-frame strict test:
    # Here frame 1 sees the quad shifted off-frame on X or masked too -> let's test both 1-frame and 2-frame cases!
    img1 = np.full((64, 64, 3), (30, 210, 30), dtype=np.uint8)  # BGR -> bright green
    cv2.imwrite(str(f1 / "rgb.jpg"), img1)

    tiles = tmp_path / "tiles"
    run_tiles([src], tiles, [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92], 0.02, 8)
    return src, tiles, f0, f1


def test_bounded_cache_and_8192_scheduling_guard():
    cache = BoundedFrameCache(max_items=3, max_bytes=2 * 1024 * 1024)
    a1 = np.zeros((512, 512, 4), dtype=np.uint8)  # 1 MiB
    a2 = np.ones((512, 512, 4), dtype=np.uint8)   # 1 MiB
    a3 = np.full((512, 512, 4), 2, dtype=np.uint8)  # 1 MiB (exceeds 2 MiB budget -> evicts a1!)
    cache.put("k1", (a1,))
    cache.put("k2", (a2,))
    assert cache.get("k1") is not None
    cache.put("k3", (a3,))
    st = cache.stats()
    assert st["evictions"] >= 1
    assert st["current_bytes"] <= 2 * 1024 * 1024
    # Buffer reuse
    s1 = cache.acquire_scratch_f32((64, 64))
    s2 = cache.acquire_scratch_f32((64, 64))
    assert s1 is s2

    # 8192 must be blocked unless BOTH validated_bounded_baking=True and allow_8192=True
    with pytest.raises(ValueError, match="8192"):
        schedule_atlas_config(8192, 256)
    with pytest.raises(ValueError, match="8192"):
        schedule_atlas_config(8192, 256, validated_bounded_baking=True, allow_8192=False)
    ok8k = schedule_atlas_config(8192, 256, available_memory_bytes=16 * 1024**3, validated_bounded_baking=True, allow_8192=True)
    assert ok8k["atlas_size"] == 8192
    assert ok8k["block_size"] in VALID_BLOCK_SIZES

    # Low RAM steps down atlas/block cleanly
    low = schedule_atlas_config(4096, 512, available_memory_bytes=150 * 1024 * 1024)
    assert low["downscaled_for_memory"] is True
    assert low["atlas_size"] < 4096


def test_block_baking_cancel_resume_and_benchmark(tmp_path):
    src, _, _, _ = _plane_mesh_and_frames(tmp_path)
    verts = np.array([
        [-0.12, -0.12, -1.0],
        [0.12, -0.12, -1.0],
        [0.12, 0.12, -1.0],
        [-0.12, 0.12, -1.0],
    ])
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    ov, of, ouvs = build_uv_atlas(verts, faces, atlas_size=256)
    net = {"ready_for_export": True, "reference": src.name, "T_reference_session": {src.name: np.eye(4).tolist()}}
    frames, _ = index_frames([src], net, 1)

    ckpt_dir = tmp_path / "ckpt"
    cancel_evt = threading.Event()
    calls = {"n": 0}

    def on_progress(done, total, msg):
        calls["n"] += 1
        if done >= 1:
            cancel_evt.set()

    with pytest.raises(BakingCancelledError):
        bake_atlas(
            ov, of, ouvs, frames,
            atlas_size=256, block_size=128,
            checkpoint_dir=ckpt_dir, cancel_event=cancel_evt, progress=on_progress,
        )

    # Resume on same checkpoint dir completes and reuses at least 1 saved block
    png_resumed, st_resumed = bake_atlas(
        ov, of, ouvs, frames,
        atlas_size=256, block_size=128, checkpoint_dir=ckpt_dir,
    )
    png_fresh, st_fresh = bake_atlas(
        ov, of, ouvs, frames,
        atlas_size=256, block_size=128,
    )
    assert st_resumed["blocks_resumed"] >= 1
    assert st_resumed["observed_texels"] == st_fresh["observed_texels"]
    assert st_resumed["texels_per_m2"] > 0.0

    # Benchmark vs float64 baseline & honest Metal capability evaluation
    bench = benchmark_uv_baking(ov, of, ouvs, frames, atlas_size=256, block_sizes=(128, 256))
    assert bench["float64_peak_accumulator_bytes"] > 0
    run_128 = next(r for r in bench["block_runs"] if r["block_size"] == 128)
    assert run_128["peak_accumulator_bytes"] < bench["float64_peak_accumulator_bytes"]
    assert bench["metal_evaluation"]["metal_texture_bake_shader_implemented"] is False


def test_tag_mask_modes_archival_prefer_and_strict_clean(tmp_path):
    assert normalize_tag_mask_mode(True) == "prefer_clean"
    assert normalize_tag_mask_mode(False) == "archival"
    assert normalize_tag_mask_mode(mask_tags=True) == "prefer_clean"
    assert normalize_tag_mask_mode(mask_tags=False) == "archival"
    assert normalize_tag_mask_mode("Strict clean") == "strict_clean"

    src, tiles, f0, f1 = _plane_mesh_and_frames(tmp_path)
    # Put an AprilTag covering the entire quad in BOTH frames so only masked observations exist for those texels
    tag_doc = json.dumps({
        "schema_version": 1, "family": "tag36h11", "image_width": 64, "image_height": 64,
        "detections": [{"id": 7, "corners_px": [[0, 0], [63, 0], [63, 63], [0, 63]]}],
    })
    (f0 / "apriltags.json").write_text(tag_doc)
    (f1 / "apriltags.json").write_text(tag_doc)
    raw_sha = (f0 / "rgb.jpg").read_bytes()

    out_arch = tmp_path / "scene_archival"
    res_arch = export_appearance(tiles, [src], out_arch, mode="uv", atlas_size=128, tag_mask_mode="archival", block_size=128)
    assert res_arch["tag_mask_mode"] == "archival"
    assert sum(t["strict_excluded_texels"] for t in res_arch["tiles"]) == 0
    assert sum(t["colored_texels"] for t in res_arch["tiles"]) > 0

    out_pref = tmp_path / "scene_prefer"
    res_pref = export_appearance(tiles, [src], out_pref, mode="uv", atlas_size=128, tag_mask_mode="prefer_clean", block_size=128)
    assert sum(t["fallback_masked_texels"] for t in res_pref["tiles"]) > 0
    assert sum(t["missing_coverage_texels"] for t in res_pref["tiles"]) == 0

    out_strict = tmp_path / "scene_strict"
    res_strict = export_appearance(
        tiles, [src], out_strict, mode="uv", atlas_size=128, tag_mask_mode="strict_clean", block_size=128, compress_ktx2=True
    )
    assert sum(t["colored_texels"] for t in res_strict["tiles"]) == 0
    assert sum(t["strict_excluded_texels"] for t in res_strict["tiles"]) > 0
    assert sum(t["missing_coverage_texels"] for t in res_strict["tiles"]) > 0
    assert any("missing_coverage_uri" in t and (out_strict / t["missing_coverage_uri"]).is_file() for t in res_strict["tiles"])
    # Lossless archival PNG preserved alongside optional KTX2 status report
    assert any("archival_png_uri" in t and (out_strict / t["archival_png_uri"]).is_file() for t in res_strict["tiles"])
    assert any("ktx2_status" in t for t in res_strict["tiles"])
    # Source photographs untouched
    assert (f0 / "rgb.jpg").read_bytes() == raw_sha


def test_white_balance_multiband_and_ktx2_helper(tmp_path):
    P = projection([[80, 0, 31.5], [0, 80, 31.5], [0, 0, 1]], np.eye(4))
    xs, ys = np.meshgrid(np.linspace(-0.1, 0.1, 16), np.linspace(-0.1, 0.1, 16))
    pts = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, -1.0)])
    normals = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(pts), 1))
    d = np.ones((64, 64), np.float32)
    c = np.full((64, 64), 2, dtype=np.uint8)
    # Frame 0 neutral gray [160, 160, 160], Frame 1 warm yellow/red tint [185, 160, 130]
    rgb0 = np.full((64, 64, 3), [160, 160, 160], np.uint8)
    rgb1 = np.full((64, 64, 3), [185, 160, 130], np.uint8)
    T = np.eye(4)
    m = {"quality": {"sharpness": 12}}
    frames = [(Path("w0"), m, None, T, P, 64, 64, ()), (Path("w1"), m, None, T, P, 64, 64, ())]
    data = {Path("w0"): (d, c, rgb0), Path("w1"): (d, c, rgb1)}

    wb = estimate_white_balance_gains(pts, normals, frames, 0.03, lambda fld, *_: data[fld])
    # Frame 1 has excess red and deficit blue -> blue gain should increase relative to red gain
    assert wb[1, 2] > wb[1, 0] * 1.15

    verts = np.array([[-0.1, -0.1, -1.0], [0.1, -0.1, -1.0], [0.1, 0.1, -1.0], [-0.1, 0.1, -1.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    ov, of, ouvs = build_uv_atlas(verts, faces, atlas_size=128)
    png_mb, st_mb = bake_atlas(
        ov, of, ouvs, frames, atlas_size=128, block_size=128,
        white_balance=True, multi_band=True, load_fn=lambda fld, *_: data[fld],
        visible_fn=lambda *a, **k: True,
    )
    assert st_mb["multi_band_blending"] is True
    assert st_mb["white_balance_applied"] is True
    assert st_mb["observed_texels"] > 0

    ktx_res = export_ktx2_texture(png_mb, tmp_path / "vis.ktx2", preserve_archival_png_path=tmp_path / "arch.png")
    assert ktx_res["archival_png_preserved"] is True
    assert (tmp_path / "arch.png").is_file()


def test_studio_capabilities_reports_texturing(tmp_path):
    client = TestClient(create_app(tmp_path))
    r = client.get("/api/capabilities")
    assert r.status_code == 200
    body = r.json()
    assert "texturing" in body
    assert body["texturing"]["active_backend"] == "cpu_bounded_float32_blocks"
    assert evaluate_metal_texturing()["active_backend"] == "cpu_bounded_float32_blocks"
