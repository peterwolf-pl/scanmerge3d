import json
import sys
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np

from scanmerge3d.__main__ import main as cli_main
from scanmerge3d.appearance import export as export_colored_scene
from scanmerge3d.exporters import (
    ALL_EXPORT_FORMATS,
    export_scene_bundle,
    validate_dxf_section,
    validate_e57,
    validate_ifc,
    validate_las,
    validate_obj,
    validate_ogc_tiles,
    validate_ply,
    validate_stl,
)
from scanmerge3d.gaussian_splats import build_experimental_splats, load_splat_preview_bytes
from scanmerge3d.lod import export_lod
from scanmerge3d.streaming_planner import SpatialSceneStreamer
from scanmerge3d.studio import create_app
from scanmerge3d.tiles import run
from test_tiles import fixture


def _make_scene_and_capture(ws: Path, scene_name: str = "room-base") -> tuple[Path, Path]:
    src = ws / "captures" / "A.scanmerge"
    src.parent.mkdir(parents=True, exist_ok=True)
    fixture(src)
    for folder in src.glob("frame_*"):
        # Textured RGB gradient so UV + splat colors carry non-uniform signal
        y_idx, x_idx = np.indices((64, 64))
        bgr = np.stack(
            [
                np.full((64, 64), 90, dtype=np.uint8),
                ((x_idx * 3) % 255).astype(np.uint8),
                ((y_idx * 3 + 40) % 255).astype(np.uint8),
            ],
            axis=-1,
        )
        cv2.imwrite(str(folder / "rgb.jpg"), bgr)

    tiles = ws / "tiles" / "room"
    run([src], tiles, [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92], voxel=0.02, cells=8, backend="cpu")
    room_scene = ws / "scenes" / scene_name
    export_colored_scene(tiles, [src], room_scene, mode="uv", atlas_size=128)
    return src, room_scene


def test_phase11_multiformat_exporters_and_independent_validators(tmp_path):
    ws = tmp_path / "ws"
    _, room_scene = _make_scene_and_capture(ws)
    scene_before = (room_scene / "scene.json").read_bytes()

    out_dir = ws / "exports" / "bundle-1"
    report = export_scene_bundle(
        room_scene,
        out_dir,
        ALL_EXPORT_FORMATS,
        section_axis="z",
        section_coord_m=-1.0,
    )

    # Source archival scene remains completely untouched
    assert (room_scene / "scene.json").read_bytes() == scene_before

    # Explicit archival vs visualization folder separation
    assert (out_dir / "export-manifest.json").is_file()
    assert (out_dir / "archival").is_dir()
    assert (out_dir / "visualization").is_dir()
    assert report["provenance"]["units"] == "m"
    assert report["provenance"]["source_tileset_sha256"]

    exports = report["exports"]
    for fmt in ("glb", "ply", "obj", "stl", "las", "e57", "ogc_3dtiles", "dxf_section", "ifc"):
        assert exports[fmt]["valid"] is True, f"Validator failed for {fmt}: {exports[fmt]}"

    # Run independent validators directly on the generated archival/viz files
    assert validate_ply(Path(exports["ply"]["path"]))["vertices"] == exports["glb"]["vertices"]
    assert validate_obj(Path(exports["obj"]["path"]))["faces"] == exports["glb"]["faces"]
    assert validate_stl(Path(exports["stl"]["path"]))["triangles"] == exports["glb"]["faces"]
    assert validate_las(Path(exports["las"]["path"]))["points"] == exports["glb"]["vertices"]
    assert validate_e57(Path(exports["e57"]["path"]))["crc32c_verified"] is True
    assert validate_ogc_tiles(Path(exports["ogc_3dtiles"]["path"]))["version"] == "1.1"
    assert validate_dxf_section(Path(exports["dxf_section"]["path"]))["units_code"] == 6
    ifc_check = validate_ifc(Path(exports["ifc"]["path"]))
    assert ifc_check["schema"] == "IFC4"
    assert exports["ifc"]["experimental"] is True
    assert exports["ifc"]["conformance_tested"] is False

    # Optional external CLI formats report status honestly (never silently faked)
    assert "generated" in exports["usdz"]
    assert "valid" in exports["laz"]


def test_phase11_spatial_scene_streamer_sse_and_budget():
    manifest = {
        "reference": "ref.scanmerge",
        "source_tileset_sha256": "abc123",
        "tiles": [
            {
                "id": "tile_near",
                "bounds_m": [[-0.5, -0.5, -2.5], [0.5, 0.5, -1.5]],
                "levels": [
                    {"level": 0, "uri": "near_0.glb", "bytes": 4000, "geometric_error_m": 0.002},
                    {"level": 1, "uri": "near_1.glb", "bytes": 1500, "geometric_error_m": 0.02},
                    {"level": 2, "uri": "near_2.glb", "bytes": 600, "geometric_error_m": 0.15},
                ],
            },
            {
                "id": "tile_far",
                "bounds_m": [[-0.5, -0.5, -45.5], [0.5, 0.5, -44.5]],
                "levels": [
                    {"level": 0, "uri": "far_0.glb", "bytes": 4000, "geometric_error_m": 0.002},
                    {"level": 1, "uri": "far_1.glb", "bytes": 1500, "geometric_error_m": 0.02},
                    {"level": 2, "uri": "far_2.glb", "bytes": 600, "geometric_error_m": 0.08},
                ],
            },
            {
                "id": "tile_behind",
                "bounds_m": [[-0.5, -0.5, 8.0], [0.5, 0.5, 9.0]],
                "levels": [
                    {"level": 0, "uri": "behind_0.glb", "bytes": 2000, "geometric_error_m": 0.005},
                ],
            },
        ],
    }

    streamer = SpatialSceneStreamer(manifest)
    plan = streamer.plan_frame(
        eye=[0.0, 0.0, 0.0],
        target=[0.0, 0.0, -10.0],
        viewport_height=720,
        max_sse_px=2.5,
        memory_budget_bytes=4200,
    )
    selected_by_id = {item["id"]: item for item in plan["selected_assets"]}
    prefetch_by_id = {item["id"]: item for item in plan["background_prefetch"]}

    # Behind-camera tile is frustum culled completely
    assert "tile_behind" not in selected_by_id
    assert "tile_behind" not in prefetch_by_id

    # Near tile gets fine LOD (level 0), far tile overflows budget -> background prefetch at coarser LOD
    assert "tile_near" in selected_by_id
    assert selected_by_id["tile_near"]["level"] == 0
    assert plan["used_bytes"] <= 4200
    assert "tile_far" in prefetch_by_id
    assert prefetch_by_id["tile_far"]["level"] >= 1


def test_phase11_experimental_gaussian_splats_strict_separation(tmp_path):
    ws = tmp_path / "ws"
    src, _ = _make_scene_and_capture(ws)

    splat_dir = ws / "experimental_splats" / "room-splats"
    res = build_experimental_splats([src], splat_dir, frame_step=1, max_gaussians=4000)

    assert res["is_metric_ground_truth"] is False
    assert res["never_substitute_metric_geometry"] is True
    assert res["presentation_category"] == "photorealistic_visualization"
    assert res["gaussian_count"] > 0
    assert res["imported_camera_poses"] > 0
    assert (splat_dir / "splats.ply").is_file()
    assert (splat_dir / "splat-manifest.json").is_file()

    preview = load_splat_preview_bytes(splat_dir, limit=256)
    assert len(preview) > 0
    assert len(preview) % 15 == 0


def test_phase11_studio_api_and_cli(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    src, room_scene = _make_scene_and_capture(ws)
    lod_scene = ws / "scenes" / "room-lod"
    export_lod(ws / "tiles" / "room", lod_scene, room="Lab")

    with TestClient(create_app(ws)) as client:
        headers = {"Origin": "http://127.0.0.1:8765"}

        # Path traversal guard
        bad = client.post("/api/scenes/../bad/export", headers=headers, json={"formats": ["ply"]})
        assert bad.status_code in (400, 404)

        # Export bundle via Studio API
        exp_res = client.post(
            "/api/scenes/room-base/export",
            headers=headers,
            json={"formats": ["glb", "ply", "stl", "e57", "dxf_section"], "output_name": "api-exp"},
        )
        assert exp_res.status_code == 200, exp_res.text
        exp_json = exp_res.json()
        assert exp_json["exports"]["e57"]["crc32c_verified"] is True
        assert (ws / "exports" / "api-exp" / "archival" / "room-base.e57").is_file()

        # Stream plan via Studio API (using LOD scene)
        sp_res = client.post(
            "/api/scenes/room-lod/stream-plan",
            headers=headers,
            json={"eye": [0.0, 0.0, 1.5], "target": [0.0, 0.0, -1.0], "memory_budget_bytes": 10_000_000},
        )
        assert sp_res.status_code == 200, sp_res.text
        assert sp_res.json()["used_bytes"] <= 10_000_000

        # Experimental Gaussian Splatting API (strictly separated)
        cr_sp = client.post(
            "/api/experimental/splats",
            headers=headers,
            json={"name": "test-splat", "sessions": ["A.scanmerge"], "frame_step": 1, "max_gaussians": 2000},
        )
        assert cr_sp.status_code == 200, cr_sp.text
        assert cr_sp.json()["is_metric_ground_truth"] is False

        lst_sp = client.get("/api/experimental/splats")
        assert lst_sp.status_code == 200
        assert lst_sp.json()["splats"][0]["name"] == "test-splat"

        prev_sp = client.get("/api/experimental/splats/test-splat/preview")
        assert prev_sp.status_code == 200
        assert len(prev_sp.content) > 0 and len(prev_sp.content) % 15 == 0

    # CLI wiring sanity check: export & splats subcommands
    cli_out = tmp_path / "cli-export"
    monkeypatch.setattr(
        sys, "argv",
        ["scanmerge3d", "export", str(room_scene), str(cli_out), "--formats", "glb", "ply", "stl"],
    )
    cli_main()
    assert (cli_out / "archival" / "room-base.stl").is_file()

    cli_splat = tmp_path / "cli-splats"
    monkeypatch.setattr(
        sys, "argv",
        ["scanmerge3d", "splats", str(cli_splat), str(src), "--frame-step", "1", "--max-gaussians", "1500"],
    )
    cli_main()
    assert (cli_splat / "splat-manifest.json").is_file()
