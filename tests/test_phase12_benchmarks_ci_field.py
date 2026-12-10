import json
import sys

from fastapi.testclient import TestClient

from scanmerge3d.__main__ import main as cli_main
from scanmerge3d.benchmarks import run_benchmark_suite
from scanmerge3d.field_validation import create_two_room_protocol_template, evaluate_two_room_validation
from scanmerge3d.studio import create_app


def _valid_two_room_payload() -> dict:
    return {
        "schema_version": 1,
        "hardware_verified": True,
        "synthetic_only": False,
        "operator": "Jan Kowalski",
        "site": "MKA Press Hall + Bindery",
        "rooms": [
            {"room_id": "room_a", "label": "Press Hall", "sessions": ["A1.scanmerge"], "devices": ["iPhone15Pro-1"]},
            {"room_id": "room_b", "label": "Bindery", "sessions": ["B1.scanmerge"], "devices": ["iPhone15Pro-2"]},
        ],
        "cross_room_closures": [
            {"name": "connecting_doorway_width", "surveyed_m": 1.182, "reconstructed_m": 1.189},
            {"name": "floor_elevation_step", "surveyed_m": 0.000, "reconstructed_m": 0.006},
        ],
        "cross_device_repeatability": [
            {"checkpoint_id": "cp_door", "device_a": "iPhone15Pro-1", "device_b": "iPhone15Pro-2", "xyz_a_m": [2.000, 1.100, -0.500], "xyz_b_m": [2.006, 1.104, -0.503]},
        ],
        "in_sample_ba_residuals": {"reproj_rmse_px": 0.62, "tag_rmse_m": 0.0031},
        "independent_measurements": [
            {"type": "independent_checkpoint", "label": "CP1", "reference_xyz_m": [1.0, 1.0, -1.0], "observed_xyz_m": [1.005, 1.002, -1.003]},
            {"type": "independent_checkpoint", "label": "CP2", "reference_xyz_m": [2.0, 1.0, -1.0], "observed_xyz_m": [2.004, 0.996, -1.004]},
            {"type": "independent_checkpoint", "label": "CP3", "reference_xyz_m": [5.0, 1.0, 1.5], "observed_xyz_m": [5.008, 1.003, 1.495]},
            {"type": "independent_checkpoint", "label": "CP4", "reference_xyz_m": [6.0, 2.0, 1.5], "observed_xyz_m": [5.994, 2.005, 1.506]},
            {"type": "laser_distance", "label": "Room A diag", "measured_distance_m": 6.420, "reconstructed_value_m": 6.428},
            {"type": "laser_distance", "label": "Room B span", "measured_distance_m": 4.810, "reconstructed_value_m": 4.803},
            {"type": "scale_bar", "label": "Inv scale bar", "reference_length_m": 1.500, "reconstructed_value_m": 1.502},
            {"type": "machine_dimension", "label": "Cylinder press width", "measured_dimension_m": 1.840, "reconstructed_value_m": 1.846},
        ],
        "visual_checklist": {
            "non_destructive_heritage_surface_verified": True,
            "apriltag_36h11_no_qr_aruco_verified": True,
            "no_cad_unverified_substitution": True,
            "ceiling_floor_doorway_seam_checked": True,
        },
    }


def test_phase12_reproducible_benchmark_suite(tmp_path):
    bm_out = tmp_path / "bench.json"
    rep = run_benchmark_suite(scales=(100, 1000), output_json=bm_out)

    assert bm_out.is_file()
    loaded = json.loads(bm_out.read_text(encoding="utf-8"))
    assert loaded["is_field_validation"] is False
    assert [row["frames"] for row in loaded["frame_scaling"]] == [100, 1000]
    for row in loaded["frame_scaling"]:
        assert row["wall_seconds"] > 0.0
        assert row["frames_per_second"] > 0.0
        assert row["allocated_sparse_blocks"] > 0
        assert row["process_peak_rss_bytes"] > 0

    validated = set(rep["streaming_and_exports"]["validated_formats"])
    assert {"glb", "ply", "obj", "stl", "las", "e57", "ogc_3dtiles", "dxf_section", "ifc"} <= validated


def test_phase12_two_room_field_validation_gates():
    # Default unverified template MUST fail fail-closed
    tmpl = create_two_room_protocol_template()
    r0 = evaluate_two_room_validation(tmpl)
    assert r0["field_validation_passed"] is False
    assert r0["failure_reasons"]

    # Synthetic flag cannot bypass field gate even with good numbers
    synth = _valid_two_room_payload()
    synth["synthetic_only"] = True
    r_synth = evaluate_two_room_validation(synth)
    assert r_synth["field_validation_passed"] is False

    # Valid independent hardware-verified survey passes and preserves separation of residuals
    ok_res = evaluate_two_room_validation(_valid_two_room_payload())
    assert ok_res["field_validation_passed"] is True, ok_res["failure_reasons"]
    assert ok_res["summary"]["rooms_evaluated"] == 2
    assert ok_res["accuracy_report"]["independent_accuracy"]["rmse_m"] < 0.030

    # Doorway closure failure rejects whole protocol
    bad_door = _valid_two_room_payload()
    bad_door["cross_room_closures"][0]["reconstructed_m"] = 1.250  # 68 mm error
    r_door = evaluate_two_room_validation(bad_door)
    assert r_door["field_validation_passed"] is False
    assert any("Doorway/closure error" in msg for msg in r_door["failure_reasons"])


def test_phase12_studio_api_and_cli(tmp_path, monkeypatch, capsys):
    with TestClient(create_app(tmp_path / "ws")) as client:
        headers = {"Origin": "http://127.0.0.1:8765"}
        t_res = client.get("/api/validation/two-room/template")
        assert t_res.status_code == 200
        assert t_res.json()["hardware_verified"] is False

        v_res = client.post("/api/validation/two-room", headers=headers, json=_valid_two_room_payload())
        assert v_res.status_code == 200
        assert v_res.json()["field_validation_passed"] is True

    bm_file = tmp_path / "cli-bench.json"
    monkeypatch.setattr(sys, "argv", ["scanmerge3d", "benchmark", "--scales", "50", "--output", str(bm_file)])
    cli_main()
    assert bm_file.is_file()

    monkeypatch.setattr(sys, "argv", ["scanmerge3d", "field-validate", "--template"])
    capsys.readouterr()
    cli_main()
    out_txt = capsys.readouterr().out
    assert "hardware_verified" in out_txt
