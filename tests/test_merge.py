"""Synthetic captures; mock tag extraction only, not the registration or PLY export."""
import json
from time import monotonic, sleep

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation

import scanmerge3d.studio as studio
from scanmerge3d.aggregate import aggregate_aligned_clouds, sample_aligned_clouds
from scanmerge3d.pointcloud import VERTEX
from scanmerge3d.preview import PROPERTIES, ply_layout
from scanmerge3d.registration import transform_points
from test_studio import _make_capture

ORIGIN = {"origin": "http://127.0.0.1:8765"}
REF, MID, END = "ref.scanmerge", "mid.scanmerge", "end.scanmerge"


def _captures(tmp_path, monkeypatch, case):
    transforms, observations = {}, {}
    square = np.array([[0, 0, 0], [.1, 0, 0], [.1, .1, 0], [0, .1, 0]])
    world_tags = [square + [i * .23, i % 3 * .19, i % 2 * .31] for i in range(6)]
    ids = {REF: [0, 1, 2], MID: list(range(6)), END: [3, 4, 5]}
    if case == "conflict":
        ids[REF].append(3)
    if case == "disconnected":
        ids[END] = []
    names = [MID, REF] if case in ("pair", "conflict") else [END, REF, MID]
    for i, name in enumerate(names):
        _make_capture(tmp_path, name)
        folder = tmp_path / "captures" / name / "segment_000000"
        T = np.eye(4)
        if name != REF:
            T[:3, :3] = Rotation.from_euler("y", 19 + 10 * i, degrees=True).as_matrix()
            T[:3, 3] = [.4, .2 * i, -.3]
        transforms[name] = T
        local = np.linalg.inv(T)
        for frame in sorted(folder.iterdir()):
            cv2.imwrite(str(frame / "rgb.jpg"), np.full((64, 64, 3), 50 + i * 40, dtype=np.uint8))
            path = frame / "frame.json"
            info = json.loads(path.read_text())
            info["T_arkit_camera"] = (local @ info["T_arkit_camera"]).tolist()
            path.write_text(json.dumps(info))
        corners = {str(k): transform_points(local, world_tags[k]).tolist() for k in ids[name]}
        if case == "conflict" and name == MID:
            corners["3"] = (np.array(corners["3"]) + [.4, 0, 0]).tolist()
        observations[name] = {"corners": corners, "rejected_tags": {}}
    monkeypatch.setattr(studio, "extract", lambda path, registry: observations[path.name])
    (tmp_path / "measured-markers.json").write_text('{"markers": []}')
    return names, transforms


def _submit(client, tmp_path, names, refine=False):
    spec = {"workspace": str(tmp_path.resolve()), "reference": REF, "sessions": names, "refine": refine}
    response = client.post("/api/merge", headers=ORIGIN, json=spec)
    assert response.status_code == 200, response.text
    job = response.json()["id"]
    deadline = monotonic() + 10
    while monotonic() < deadline:
        state = client.get(f"/api/jobs/{job}").json()
        if state["state"] in ("complete", "failed"):
            return job, state
        sleep(.02)
    pytest.fail(f"Merge did not finish: {state}")


@pytest.mark.parametrize("case", ["pair", "network"])
def test_merge_rigid_exports_and_samples_all_captures(tmp_path, monkeypatch, case):
    names, expected = _captures(tmp_path, monkeypatch, case)
    sources = {p: p.read_bytes() for p in (tmp_path / "captures").rglob("*") if p.is_file()}
    if case == "pair":
        def no_overlap(*args, **kwargs):
            raise ValueError("Insufficient overlap")
        monkeypatch.setattr(studio, "refine", no_overlap)
    with TestClient(studio.create_app(tmp_path)) as client:
        catalog = client.get("/api/merge").json()
        assert catalog["workspace"] == str(tmp_path.resolve())
        assert {c["name"] for c in catalog["captures"]} == set(names)
        job, state = _submit(client, tmp_path, names, refine=True)
        assert state["state"] == "complete", state
        if case == "pair":
            assert "ICP not applied" in state["notices"][0]
        else:
            assert "kept the rigid tag network" in state["notices"][0]
        base = f"/api/merge/{job}"
        preview = client.get(base + "/preview")
        assert preview.status_code == 200
        assert set(np.frombuffer(preview.content, dtype=VERTEX)["red"]) == {50 + i * 40 for i in range(len(names))}
        response = client.get(base + "/download")
        assert response.status_code == 200
        assert "attachment;" in response.headers["content-disposition"]
        assert not any(d["id"] == job for d in client.get("/api/results").json())
    folder = tmp_path / "results" / job / "merge"
    merged = folder / "merged.ply"
    assert response.content == merged.read_bytes()
    offset, count = ply_layout(merged)
    assert count == state["vertices"] == 128 * len(names)
    info = json.loads((folder / "merge.json").read_text())
    assert info["units"] == "m" and info["reference"] == REF
    diag = json.loads((folder / info["diagnostic"]).read_text())
    transforms = diag["T_reference_session"] if case == "network" else {REF: np.eye(4), MID: diag["T_target_source"]}
    points = []
    assert [entry["capture"] for entry in info["clouds"]] == names
    for entry in info["clouds"]:
        cloud = folder / entry["file"]
        start, _ = ply_layout(cloud)
        points.append(cloud.read_bytes()[start:])
        np.testing.assert_allclose(transforms[entry["capture"]], expected[entry["capture"]], atol=1e-8)
    assert response.content[offset:] == b"".join(points)
    xyz = [np.column_stack([np.frombuffer(p, dtype=VERTEX)[axis] for axis in "xyz"]) for p in points]
    for p in xyz:
        np.testing.assert_allclose(p, xyz[names.index(REF)], atol=1e-7)
    assert all(p.read_bytes() == data for p, data in sources.items())


def test_merge_accepts_moderate_vio_drift_when_refined(tmp_path, monkeypatch):
    names, _ = _captures(tmp_path, monkeypatch, "network")
    orig_extract = studio.extract

    def drifted_extract(path, registry):
        out = orig_extract(path, registry)
        if path.name == MID:
            c = json.loads(json.dumps(out["corners"]))
            # Perturb tag 5 relative to tags 3,4 by ~7.2 cm (exceeds 15mm rigid gate, fits 45/80mm VIO drift gate).
            if "5" in c:
                c["5"] = (np.asarray(c["5"], float) + np.array([0.060, 0.0, -0.040])).tolist()
            out["corners"] = c
        return out

    monkeypatch.setattr(studio, "extract", drifted_extract)
    with TestClient(studio.create_app(tmp_path)) as client:
        job, state = _submit(client, tmp_path, names, refine=True)
        assert state["state"] == "complete", state
        diag = json.loads((tmp_path / "results" / job / "merge" / "network.json").read_text())
        assert diag["ready_for_export"] is True
        assert diag["drift_relaxed_threshold_m"] in (0.045, 0.08)


@pytest.mark.parametrize("case, error", [("disconnected", "Disconnected"), ("conflict", "Conflicting shared")])
def test_merge_rejects_bad_registration(tmp_path, monkeypatch, case, error):
    names, _ = _captures(tmp_path, monkeypatch, case)
    with TestClient(studio.create_app(tmp_path)) as client:
        job, state = _submit(client, tmp_path, names)
        assert state["state"] == "failed" and error in state["error"]
        for endpoint in ("preview", "download"):
            assert client.get(f"/api/merge/{job}/{endpoint}").status_code == 404
    assert not list((tmp_path / "results").rglob("*.ply"))


def test_merge_request_guards(tmp_path):
    with TestClient(studio.create_app(tmp_path)) as client:
        spec = {"workspace": "wrong", "reference": REF, "sessions": [REF, MID]}
        assert client.post("/api/merge", json=spec).status_code == 403
        assert client.post("/api/merge", headers={**ORIGIN, "host": "remote"}, json=spec).status_code == 403
        assert "workspace changed" in client.post("/api/merge", headers=ORIGIN, json=spec).text
        spec["workspace"] = str(tmp_path.resolve())
        assert client.post("/api/merge", headers=ORIGIN, json={**spec, "allow_assisted": True}).status_code == 422
        assert client.post("/api/merge", headers=ORIGIN, json={**spec, "base_job": "other"}).status_code == 422
        assert client.post("/api/merge", headers=ORIGIN, json={**spec, "reference": END}).status_code == 400


def test_merge_preview_quota_and_no_partial_output(tmp_path):
    def cloud(name, n, red):
        path = tmp_path / name
        records = np.zeros(n, dtype=VERTEX)
        records["red"] = red
        header = [b"ply", b"format binary_little_endian 1.0", f"element vertex {n}".encode(), *PROPERTIES, b"end_header"]
        path.write_bytes(b"\n".join(header) + b"\n" + records.tobytes())
        return path

    big, small = cloud("big.ply", 150_000, 1), cloud("small.ply", 1, 2)
    sample = np.frombuffer(sample_aligned_clouds([big, small]), dtype=VERTEX)
    assert len(sample) == 50_001 and sample["red"][-1] == 2
    broken = cloud("broken.ply", 2, 0)
    broken.write_bytes(broken.read_bytes()[:-1])
    output = tmp_path / "merged.ply"
    with pytest.raises(ValueError, match="Invalid PLY vertex count"):
        aggregate_aligned_clouds([big, broken], output)
    assert not output.exists()
    assert aggregate_aligned_clouds([big, small], output) == 150_001
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        aggregate_aligned_clouds([small, big], output)
    assert output.read_bytes() == original
