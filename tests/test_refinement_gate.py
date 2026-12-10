"""Phase 1.2 regression tests for unified BA validation across all entry points."""
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import scanmerge3d.studio as studio
from scanmerge3d.network import register_network
from scanmerge3d.refinement_gate import (
    MAX_ANGLE_DEG,
    MAX_SHIFT_M,
    apply_submap_proposal,
    metric_pose,
    validate_saved_network,
)
from scanmerge3d.registry import Registry
from scanmerge3d.submap_ba import optimize_submaps
from test_studio import _make_capture


def _base_network(sessions=("ref.scanmerge", "mov.scanmerge")):
    return {
        "reference": sessions[0],
        "units": "m",
        "ready_for_export": True,
        "disconnected": [],
        "optimizer_converged": True,
        "edges": [{"a": sessions[0], "b": sessions[1], "consistent": True}],
        "T_reference_session": {s: np.eye(4).tolist() for s in sessions},
    }


def _valid_proposal(shift_x=0.02, angle_deg=1.0):
    ang = np.radians(angle_deg)
    M = np.eye(4)
    M[0, 0] = np.cos(ang)
    M[0, 2] = np.sin(ang)
    M[2, 0] = -np.sin(ang)
    M[2, 2] = np.cos(ang)
    M[0, 3] = shift_x
    return {
        "submap_corrections": {
            "ref.scanmerge": [
                {"segment": "segment_000000", "index_lo": 0, "index_hi": 5,
                 "M": np.eye(4).tolist(), "pivot_reference_m": [0.0, 0.0, -1.0]},
            ],
            "mov.scanmerge": [
                {"segment": "segment_000000", "index_lo": 0, "index_hi": 5,
                 "M": M.tolist(), "pivot_reference_m": [0.0, 0.0, 0.0]},
            ],
        },
        "landmarks": {
            "1": [[0.0, 0.0, -1.0], [0.1, 0.0, -1.0], [0.1, 0.1, -1.0], [0.0, 0.1, -1.0]],
            "2": [[0.4, 0.0, -1.0], [0.5, 0.0, -1.0], [0.5, 0.1, -1.0], [0.4, 0.1, -1.0]],
            "3": [[0.0, 0.4, -1.2], [0.1, 0.4, -1.2], [0.1, 0.5, -1.2], [0.0, 0.5, -1.2]],
        },
        "metrics": {
            "submaps": 2,
            "free_submaps": 1,
            "evaluations": 4,
            "active_tags": 3,
            "tag_observations": 6,
            "overlap_pairs": 1,
            "unsupported_submaps": [],
            "positive_depth": True,
            "initial_reproj_rmse_px": 1.8,
            "final_reproj_rmse_px": 0.9,
            "initial_icp_rmse_m": 0.02,
            "final_icp_rmse_m": 0.008,
            "converged": True,
        },
    }


def test_refinement_gate_accepts_valid_and_detects_tampering():
    net = _base_network()
    prop = _valid_proposal()
    assert apply_submap_proposal(net, prop) is True
    assert net["submap_validation"]["accepted"] is True
    assert "rejected_submap_proposal" not in net
    validate_saved_network(net)

    # Strict JSON export must work cleanly.
    json.dumps(net, allow_nan=False)

    # Mutating accepted geometry or stripping acceptance must fail validation.
    tampered = json.loads(json.dumps(net))
    tampered["submap_corrections"]["mov.scanmerge"][0]["M"][0][3] += 0.01
    with pytest.raises(ValueError, match="missing or changed"):
        validate_saved_network(tampered)

    legacy = json.loads(json.dumps(net))
    legacy.pop("submap_acceptance")
    with pytest.raises(ValueError, match="missing submap acceptance"):
        validate_saved_network(legacy)


@pytest.mark.parametrize("mutator, expected_msg", [
    (lambda p: p["metrics"].update({"converged": False}), "did not converge"),
    (lambda p: p["metrics"].update({"final_reproj_rmse_px": 2.1}), "Reprojection worsened"),
    (lambda p: p["metrics"].update({"final_reproj_rmse_px": 3.5, "initial_reproj_rmse_px": 4.0}), "exceeds pixel bound"),
    (lambda p: p["metrics"].update({"final_icp_rmse_m": 0.03}), "overlap error worsened"),
    (lambda p: p["metrics"].update({"active_tags": 2}), "active_tags"),
    (lambda p: p["metrics"].update({"unsupported_submaps": [1]}), "Degenerate/disconnected"),
    (lambda p: p["metrics"].update({"positive_depth": False}), "non-positive depth"),
    (lambda p: p["metrics"].pop("initial_reproj_rmse_px"), "initial_reproj_rmse_px"),
    (lambda p: p["submap_corrections"]["mov.scanmerge"][0]["M"][0].__setitem__(0, 2.0), "metric SE"),
    (lambda p: p["submap_corrections"]["mov.scanmerge"][0]["M"][0].__setitem__(3, float("nan")), "metric SE"),
    (lambda p: p["submap_corrections"]["mov.scanmerge"][0]["M"][0].__setitem__(3, MAX_SHIFT_M + 0.02), "safety bounds"),
])
def test_refinement_gate_rejects_invalid_proposals_and_preserves_prior(mutator, expected_msg):
    net = _base_network()
    assert apply_submap_proposal(net, _valid_proposal()) is True
    accepted_before = json.loads(json.dumps(net["submap_corrections"]))
    poses_before = json.loads(json.dumps(net["T_reference_session"]))

    bad = _valid_proposal(shift_x=0.03)
    mutator(bad)
    assert apply_submap_proposal(net, bad) is False
    assert expected_msg in net["submap_validation"]["reason"]
    assert net["submap_corrections"] == accepted_before
    assert net["T_reference_session"] == poses_before
    assert "rejected_submap_proposal" in net
    # Strict JSON even if rejected proposal held NaN.
    json.dumps(net, allow_nan=False)
    validate_saved_network(net)


def test_refinement_gate_rejects_rotation_bound_and_bad_checkpoint_and_fixed_session():
    net = _base_network()
    too_rotated = _valid_proposal(shift_x=0.0, angle_deg=MAX_ANGLE_DEG + 1.0)
    assert apply_submap_proposal(net, too_rotated) is False
    assert "safety bounds" in net["submap_validation"]["reason"]

    # Independent checkpoint that worsens under proposal must reject.
    net2 = _base_network()
    prop = _valid_proposal(shift_x=0.05, angle_deg=0.0)
    cps = [{
        "session": "mov.scanmerge", "segment": "segment_000000", "frame_index": 2,
        "session_xyz_m": [0.0, 0.0, -1.0],
        "reference_xyz_m": [0.0, 0.0, -1.0],  # exact before shift, 5 cm off after shift
    }]
    assert apply_submap_proposal(net2, prop, checkpoints=cps) is False
    assert "checkpoint worsened" in net2["submap_validation"]["reason"].lower()
    assert "submap_corrections" not in net2

    # Fixed session modification during incremental BA must reject.
    net3 = _base_network()
    assert apply_submap_proposal(net3, _valid_proposal()) is True
    bad_inc = _valid_proposal(shift_x=0.01)
    bad_inc["submap_corrections"]["ref.scanmerge"][0]["M"][0][3] = 0.01
    assert apply_submap_proposal(net3, bad_inc, fixed_sessions={"ref.scanmerge"}) is False
    assert "fixed submap" in net3["submap_validation"]["reason"].lower()


def test_submap_ba_empty_and_collinear_degeneracy(tmp_path):
    empty = tmp_path / "empty.scanmerge"
    empty.mkdir()
    (empty / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "session_id": "empty-id", "state": "complete", "frame_count": 0,
    }))
    res = optimize_submaps({"empty.scanmerge": empty}, {"empty.scanmerge": np.eye(4)}, {"markers": []}, "empty.scanmerge")
    assert res["metrics"]["converged"] is False
    assert "empty" in res["metrics"]["reason"]

    # Missing/non-SE(3) pose fails closed.
    bad_pose = np.eye(4)
    bad_pose[0, 0] = 2.0
    with pytest.raises(ValueError, match="metric SE"):
        metric_pose(bad_pose)


def test_network_nonconvergent_optimizer_marks_unready(monkeypatch):
    square = np.array([[0, 0, 0], [.1, 0, 0], [.1, .1, 0], [0, .1, 0]])
    tags = {str(i): square + [i * .4, (i % 3) * .6, (i % 2) * .3] for i in range(4)}

    class FakeOpt:
        success = False
        nfev = 12
        x = np.full(6, np.nan)

    import scanmerge3d.network as net_mod
    monkeypatch.setattr(net_mod, "least_squares", lambda *a, **kw: FakeOpt())
    out = register_network({"A": tags, "B": tags}, "A")
    assert out["ready_for_export"] is False
    assert out["optimizer_converged"] is False
    assert "rejected_network_proposal" in out
    json.dumps(out, allow_nan=False)


def test_studio_gates_network_extension_and_previous_job(tmp_path, monkeypatch):
    _make_capture(tmp_path, "a.scanmerge")
    _make_capture(tmp_path, "b.scanmerge")
    Registry(tmp_path / "markers.sqlite3").save(10, 0.25)

    # Create 2 sessions with 3 consistent tags for rigid alignment, while images stay blank
    # so BA finds no tags and must fail closed while preserving the rigid tag network.
    square = np.array([[0, 0, 0], [.1, 0, 0], [.1, .1, 0], [0, .1, 0]])
    obs = {str(i): (square + [i * .3, (i % 2) * .3, -1.0]).tolist() for i in range(3)}
    monkeypatch.setattr(studio, "extract", lambda p, r: {"corners": obs, "rejected_tags": {}})

    with TestClient(studio.create_app(tmp_path)) as client:
        r = client.post("/api/network", headers={"origin": "http://127.0.0.1:8765"}, json={
            "reference": "a.scanmerge", "sessions": ["a.scanmerge", "b.scanmerge"], "bundle_adjust": True,
        })
        assert r.status_code == 200
        jid = r.json()["id"]
        for _ in range(100):
            st = client.get(f"/api/jobs/{jid}").json()
            if st["state"] in ("complete", "failed"):
                break
            time.sleep(0.03)
        assert st["state"] == "complete", st
        net = st["network"]
        assert net["ready_for_export"] is True
        assert net["submap_validation"]["accepted"] is False
        assert "submap_corrections" not in net
        assert "rejected_submap_proposal" in net
        assert "refinement_warning" in net

        # Tampering with saved network.json must block downstream /api/reconstruct and /api/network extension.
        net_path = tmp_path / "results" / jid / "network.json"
        tampered = json.loads(net_path.read_text())
        tampered["submap_corrections"] = {"a.scanmerge": [{"segment": "segment_000000", "index_lo": 0, "index_hi": 1, "M": np.eye(4).tolist()}]}
        net_path.write_text(json.dumps(tampered))

        bad_rec = client.post("/api/reconstruct", headers={"origin": "http://127.0.0.1:8765"}, json={
            "sessions": ["a.scanmerge", "b.scanmerge"], "network_job": jid, "scene_name": "tampered-scene",
        })
        assert bad_rec.status_code == 400
        assert "submap acceptance" in bad_rec.text.lower()
