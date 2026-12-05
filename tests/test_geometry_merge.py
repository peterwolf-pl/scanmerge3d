"""Synthetic LiDAR geometry; no museum data or live Studio service."""
import json
from time import monotonic, sleep

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import scanmerge3d.geometry_merge as geometry
import scanmerge3d.studio as studio
from scanmerge3d.geometry_merge import GeometryRejected, register_geometry
from scanmerge3d.pointcloud import VERTEX, export_capture
from scanmerge3d.refine import read_cloud
from scanmerge3d.registration import transform_points

ORIGIN = {"origin": "http://127.0.0.1:8765"}
REF, MOV, OTHER = "reference.scanmerge", "moving.scanmerge", "other.scanmerge"


def _pose():
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("zyx", [23, -38, 14], degrees=True).as_matrix()
    T[:3, 3] = [.83, -.29, .41]
    return T


def _capture(tmp_path, name, pose, side, color):
    """Render independent viewpoints on the same asymmetric 3D fixture."""
    cap = tmp_path / "captures" / name
    h, w, focal = 144, 192, 154.
    yy, xx = np.mgrid[:h, :w] + .5
    rays = np.stack(((xx - w / 2) / focal, -(yy - h / 2) / focal, -np.ones_like(xx)), axis=-1)
    ellipsoids = [([-.56, .28, -1.65], [.29, .18, .20]), ([.02, .38, -2.35], [.22, .43, .23]),
                  ([.53, -.27, -2.0], [.35, .22, .28]), ([-.25, -.37, -2.37], [.43, .21, .22]),
                  ([.17, .01, -1.50], [.25, .16, .15]), ([.54, .38, -2.72], [.23, .28, .34]),
                  ([side * .89, .04, -2.44], [.17, .18, .14])]
    rng = np.random.default_rng(411 + side)
    for i, cam in enumerate(([-.13 + .22 * side, .10, .05], [.18 + .17 * side, -.15, .12],
                              [.03 + .10 * side, .31, .17], [-.06 + .15 * side, -.23, .11])):
        folder = cap / "segment_000000" / f"frame_{i:08d}"
        folder.mkdir(parents=True)
        z = np.full((h, w), np.inf)
        for center, size in ellipsoids:
            nr = rays / size
            origin = (np.array(cam) - center) / size
            a = np.sum(nr**2, axis=-1)
            b = nr @ origin
            c = origin @ origin - 1
            disc = b**2 - a*c
            dist = (-b - np.sqrt(np.maximum(disc, 0))) / a
            hit = (disc > 0) & (dist > 0)
            z = np.minimum(z, np.where(hit, dist, np.inf))
        valid = np.isfinite(z)
        np.asarray(np.where(valid, z + rng.normal(0, .002, z.shape), 0), dtype="<f4").tofile(folder / "depth.f32le")
        (2 * valid).astype(np.uint8).tofile(folder / "confidence.u8")
        cv2.imwrite(str(folder / "rgb.jpg"), np.full((h, w, 3), color, dtype=np.uint8))
        T = np.eye(4)
        T[:3, 3] = cam
        (folder / "frame.json").write_text(json.dumps({
            "index": i, "tracking": "normal", "timestamp_s": i + 1,
            "T_arkit_camera": (np.linalg.inv(pose) @ T).tolist(), "rgb_width": w, "rgb_height": h,
            "intrinsics": [[focal, 0, (w-1)/2], [0, focal, (h-1)/2], [0, 0, 1]],
            "depth": {"file": "depth.f32le", "width": w, "height": h, "bytes_per_pixel": 4},
            "confidence": {"file": "confidence.u8", "width": w, "height": h, "bytes_per_pixel": 1},
        }))
        # Even the merge catalog must not try to read these observations.
        (folder / "apriltags.json").write_text("not JSON")
    (cap / "manifest.json").write_text(json.dumps({"state": "complete", "schema_version": 2,
                                                   "lidar_enabled": True, "frame_count": 4}))


def _spec(tmp_path):
    return {"workspace": str(tmp_path.resolve()), "reference": REF, "sessions": [MOV, REF]}


def _job(client, spec):
    response = client.post("/api/merge", headers=ORIGIN, json=spec)
    assert response.status_code == 200, response.text
    job = response.json()["id"]
    until = monotonic() + 30
    while monotonic() < until:
        state = client.get(f"/api/jobs/{job}").json()
        if state["state"] in ("complete", "failed"):
            return job, state
        sleep(.05)
    pytest.fail(f"Geometry merge did not finish: {state}")


def test_geometry_merge_real_depth_no_tag_registry(tmp_path, monkeypatch):
    T = _pose()
    _capture(tmp_path, REF, np.eye(4), 1, 180)
    _capture(tmp_path, MOV, T, -1, 80)
    sources = {p: p.read_bytes() for p in (tmp_path / "captures").rglob("*") if p.is_file()}

    def no_tags(*args, **kwargs):
        pytest.fail("Geometry mode accessed the tag pipeline")

    with TestClient(studio.create_app(tmp_path)) as client:
        spec = _spec(tmp_path)
        response = client.post("/api/merge", headers=ORIGIN, json=spec)
        assert response.status_code == 400 and "measured AprilTag" in response.text
        spec["mode"] = "geometry"
        monkeypatch.setattr(studio, "extract", no_tags)
        monkeypatch.setattr(studio.Registry, "as_capture_registry", no_tags)
        assert {c["name"] for c in client.get("/api/merge").json()["captures"]} == {REF, MOV}
        response = client.post("/api/merge", headers=ORIGIN, json={**spec, "sessions": [MOV, REF, OTHER]})
        assert response.status_code == 400 and "exactly two" in response.text
        response = client.post("/api/merge", headers=ORIGIN, json={**spec, "mode": "unknown"})
        assert response.status_code == 422
        job, state = _job(client, spec)
        path = tmp_path / "results" / job / "merge"
        diag = json.loads((path / "geometry.json").read_text())
        assert state["state"] == "complete", diag
        preview = client.get(f"/api/merge/{job}/preview")
        assert preview.status_code == 200
        assert set(np.frombuffer(preview.content, dtype=VERTEX)["red"]) == {80, 180}
        assert client.get(f"/api/merge/{job}/download").content == (path / "merged.ply").read_bytes()
    assert all(p.read_bytes() == data for p, data in sources.items())
    fitted = np.array(diag["T_target_source"])
    assert np.linalg.norm(fitted[:3, 3] - T[:3, 3]) < .02
    assert Rotation.from_matrix(fitted[:3, :3].T @ T[:3, :3]).magnitude() < .012
    np.testing.assert_allclose(fitted[:3, :3].T @ fitted[:3, :3], np.eye(3), atol=1e-10)
    assert np.linalg.det(fitted[:3, :3]) == pytest.approx(1)
    assert diag["validation"]["observable"] and not diag["absolute_accuracy_validated"]
    for direction in ("source_to_target", "target_to_source"):
        assert .55 <= diag["validation"][direction]["overlap"] < .97
    info = json.loads((path / "merge.json").read_text())
    assert info["mode"] == "geometry" and info["reference"] == REF
    moving = next(entry for entry in info["clouds"] if entry["capture"] == MOV)
    expected_export = tmp_path / "expected-moving.ply"
    export_capture(tmp_path / "captures" / MOV, expected_export, stride=4, alignment=T)
    error = read_cloud(path / moving["file"]) - read_cloud(expected_export)
    assert np.sqrt(np.mean(np.sum(error**2, axis=1))) < .012


def _manual_selection(client, approximate_pose):
    previews, tokens = {}, {}
    for name in (MOV, REF):
        response = client.get(f"/api/scans/{name}/preview?manual=true")
        assert response.status_code == 200
        tokens[name] = response.headers["X-ScanMerge-Preview-Token"]
        records = np.frombuffer(response.content, dtype=VERTEX)
        previews[name] = np.column_stack([records[axis] for axis in "xyz"])
    # Synthetic operator: choose four widely separated actual samples whose
    # partners agree locally under the specified hypothesis.
    source = previews[MOV]
    errors, counterparts = cKDTree(previews[REF]).query(transform_points(approximate_pose, source))
    candidates = np.flatnonzero(errors < .016)
    picks = [candidates[np.argmin(errors[candidates])]]
    while len(picks) < 4:
        distance = cKDTree(source[picks]).query(source[candidates])[0]
        picks.append(candidates[np.argmax(distance)])
    return {role: {"capture": name, "preview_token": tokens[name], "indices": indices.tolist()}
            for role, name, indices in (("moving", MOV, np.asarray(picks)),
                                        ("reference", REF, counterparts[picks]))}


def test_studio_manual_start_after_failed_coarse_search(tmp_path, monkeypatch):
    T = _pose()
    _capture(tmp_path, REF, np.eye(4), 1, 180)
    _capture(tmp_path, MOV, T, -1, 80)
    monkeypatch.setattr(geometry, "_coarse", lambda *a: [])
    spec = {**_spec(tmp_path), "mode": "geometry"}
    with TestClient(studio.create_app(tmp_path)) as client:
        auto, state = _job(client, spec)
        assert state["error"] == "No geometrically supported coarse pose; insufficient distinctive overlap"
        assert client.get(f"/api/merge/{auto}/download").status_code == 404
        selection = _manual_selection(client, T)
        job, state = _job(client, {**spec, "manual_start": selection})
        diag = json.loads((tmp_path / "results" / job / "merge" / "geometry.json").read_text())
        assert state["state"] == "complete", diag
        assert "Manual start" in state["notices"][0]
        assert diag["manual_preview_selection"] == selection
        assert diag["validation"]["observable"] and "coarse_poses" not in diag
        for direction in ("source_to_target", "target_to_source"):
            assert diag["validation"][direction]["overlap"] >= geometry.MIN_OVERLAP
        np.testing.assert_allclose(diag["T_target_source"], T, atol=.02)
        assert client.get(f"/api/merge/{job}/download").status_code == 200

        manual = {**spec, "manual_start": selection}
        assert client.post("/api/merge", headers=ORIGIN, json={**manual, "mode": "apriltag"}).status_code == 400
        assert client.post("/api/merge", headers=ORIGIN, json={**manual, "reference": MOV}).status_code == 400
        invalid = {**selection, "moving": {**selection["moving"], "indices": [True, 1, 2, 3]}}
        assert client.post("/api/merge", headers=ORIGIN, json={**spec, "manual_start": invalid}).status_code == 422
        invalid["moving"]["indices"] = [0, 1, 2, 99_999]
        outside, state = _job(client, {**spec, "manual_start": invalid})
        assert state["state"] == "failed" and "outside the preview" in state["error"]
        assert client.get(f"/api/merge/{outside}/download").status_code == 404
        # Same name and unchanged preview bytes are not enough if the
        # original capture manifest changed since the points were picked.
        manifest = tmp_path / "captures" / MOV / "manifest.json"
        manifest.write_text(manifest.read_text() + "\n")
        stale, state = _job(client, manual)
        assert state["state"] == "failed" and "Manual preview changed" in state["error"]
        assert client.get(f"/api/merge/{stale}/download").status_code == 404
        assert not list((tmp_path / "results" / stale).rglob("*.ply"))


def test_studio_manual_pairs_do_not_bypass_withheld_overlap(tmp_path):
    T = _pose()
    _capture(tmp_path, REF, np.eye(4), 1, 180)
    _capture(tmp_path, MOV, T, -1, 80)
    T[:3, 3] += [.31, 0, 0]
    with TestClient(studio.create_app(tmp_path)) as client:
        selection = _manual_selection(client, T)
        job, state = _job(client, {**_spec(tmp_path), "mode": "geometry", "manual_start": selection})
        folder = tmp_path / "results" / job / "merge"
        diag = json.loads((folder / "geometry.json").read_text())
        assert diag["manual_start"]["pair_rmse_m"] < .02
        assert state["state"] == "failed" and "bidirectional surface overlap on withheld samples" in state["error"], diag
        assert not diag["accepted"]
        assert client.get(f"/api/merge/{job}/preview").status_code == 404
        assert client.get(f"/api/merge/{job}/download").status_code == 404
        assert not list(folder.glob("*.ply"))


@pytest.mark.parametrize("count", [3, 4])
def test_manual_seed_recovers_proper_metric_pose(count):
    source = np.array([[0, 0, 0], [.8, 0, 0], [0, .6, 0], [.17, .24, .6]])[:count]
    target = transform_points(_pose(), source)
    T, check = geometry.fit_manual_seed(source, target)
    np.testing.assert_allclose(T, _pose(), atol=1e-14)
    assert T.dtype == np.float64 and np.linalg.det(T[:3, :3]) == pytest.approx(1)
    assert check["pair_rmse_m"] < 1e-14


@pytest.mark.parametrize("case, reason", [("linear", "collinear"), ("same", "15 cm"),
    ("scaled", "distances disagree"), ("permuted", "distances disagree"), ("reflection", "rigid transform"),
    ("nonfinite", "finite"), ("short", "3–12")])
def test_manual_seed_rejects_invalid_pairs(case, reason):
    source = np.array([[0, 0, 0], [.8, 0, 0], [0, .6, 0], [.17, .24, .6]])
    if case == "linear":
        source = np.array([[0, 0, 0], [.4, .005, 0], [.8, 0, 0], [1.2, 0, 0]])
    if case == "same":
        source[1] = source[0]
    if case == "short":
        source = source[:2]
    target = transform_points(_pose(), source)
    if case == "scaled":
        target *= 1.25
    if case == "permuted":
        target = target[[1, 0, 2, 3]]
    if case == "reflection":
        target[:, 2] *= -1
    if case == "nonfinite":
        target[1, 2] = np.nan
    with pytest.raises(ValueError, match=reason):
        geometry.fit_manual_seed(source, target)


def test_manual_seed_does_not_bypass_six_axis_observability():
    z, angle = np.meshgrid(np.linspace(-.9, .9, 110), np.arange(170) * 2 * np.pi / 170)
    target = np.column_stack([.46 * np.cos(angle.ravel()), .46 * np.sin(angle.ravel()), z.ravel()])
    source = transform_points(np.linalg.inv(_pose()), target)
    marks = [10, 4500, 9500, 17700]
    with pytest.raises(GeometryRejected, match="does not constrain all six pose axes") as err:
        register_geometry(source, target, manual_marks=(source[marks], target[marks]))
    assert not err.value.report["validation"]["observable"]


def test_degenerate_geometry_rejects_job_and_publishes_nothing(tmp_path):
    from test_studio import _make_capture

    for name in (REF, MOV):
        _make_capture(tmp_path, name, tag_ids=())
    with TestClient(studio.create_app(tmp_path)) as client:
        job, state = _job(client, {**_spec(tmp_path), "mode": "geometry"})
        assert state["state"] == "failed" and "Degenerate" in state["error"]
        for suffix in ("preview", "download"):
            assert client.get(f"/api/merge/{job}/{suffix}").status_code == 404
    path = tmp_path / "results" / job / "merge"
    assert not list(path.glob("*.ply"))
    assert not json.loads((path / "geometry.json").read_text())["accepted"]


@pytest.mark.parametrize("manual", [False, True])
def test_spatial_shortfall_reports_both_inputs_and_keeps_quota(manual):
    # Thousands of repeated observations, but only 27 distinct spatial cells.
    axis = np.arange(3) * .04
    small = np.repeat(np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3), 100, axis=0)
    big = np.random.default_rng(815).uniform(-1, 1, (1100, 3))
    marks = np.array([[0, 0, 0], [.2, 0, 0], [0, .2, 0]])
    with pytest.raises(GeometryRejected, match=r"reference .*9/120 withheld") as failure:
        register_geometry(big, small, manual_marks=(marks, marks) if manual else None)
    stats = failure.value.report["sampling"]
    assert stats["moving"]["withheld_samples"] >= geometry.MIN_CHECK
    assert stats["reference"]["usable_points"] == 2700 and stats["reference"]["occupied_cells"] == 27
    np.testing.assert_allclose(stats["reference"]["extent_xyz_m"], [.08] * 3)
    with pytest.raises(GeometryRejected) as both:
        register_geometry(small, small)
    assert all("reason" in info for info in both.value.report["sampling"].values())


def test_auto_sampling_error_reports_named_input_and_rejects_export(tmp_path):
    _capture(tmp_path, REF, np.eye(4), 1, 180)
    _capture(tmp_path, MOV, _pose(), -1, 80)
    for path in (tmp_path / "captures" / MOV).rglob("confidence.u8"):
        path.write_bytes(bytes(path.stat().st_size))
    with TestClient(studio.create_app(tmp_path)) as client:
        job, state = _job(client, {**_spec(tmp_path), "mode": "geometry"})
        assert state["state"] == "failed" and f"moving ({MOV}): No high-confidence" in state["error"]
        assert client.get(f"/api/merge/{job}/download").status_code == 404
    path = tmp_path / "results" / job / "merge"
    diag = json.loads((path / "geometry.json").read_text())
    stats = diag["sampling"]
    assert not diag["accepted"] and not list(path.glob("*.ply"))
    assert stats["moving"]["normal_depth_confidence_frames"] == 4 and stats["moving"]["usable_points"] == 0
    assert stats["reference"]["usable_points"] > 0


def _ellipsoid(rng, size, center, count):
    p = rng.normal(size=(count, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True) * size + center


@pytest.mark.parametrize("spacing", [.025, .060, .075])
def test_normal_estimator_adapts_to_surface_density(spacing):
    xx, yy = np.mgrid[-4:5, -4:5] * spacing
    plane = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    tree = cKDTree(plane[np.any(plane != 0, axis=1)])
    normal, eligible = geometry._normals(tree, np.zeros((1, 3)))
    assert eligible[0]
    np.testing.assert_allclose(np.abs(normal[0]), [0, 0, 1], atol=1e-12)
    if spacing == .075:
        _, idx = tree.query(np.zeros(3), k=18)
        assert np.linalg.eigvalsh(np.cov(tree.data[idx], rowvar=False, bias=True))[-1] > .08**2


def test_normal_estimator_does_not_retry_shape_failures_at_smaller_scales():
    xx, yy = np.mgrid[-1:2, -1:2] * .03
    plane = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    # The nearest 8 points alone would give a perfect plane. The fuller
    # neighborhood reveals two layers rather than a single local surface.
    two_layers = np.vstack((plane, plane + [0, 0, .05]))
    line = np.column_stack((np.linspace(-.1, .1, 18), np.zeros((18, 2))))
    query = np.zeros((1, 3))
    for support in (two_layers, line, plane[:7]):
        _, eligible = geometry._normals(cKDTree(support), query)
        assert not eligible[0]


def test_normal_ceiling_rejects_before_coarse_search(monkeypatch):
    def no_search(*args, **kwargs):
        pytest.fail("Pose search cannot overcome the normal eligibility ceiling")

    monkeypatch.setattr(geometry, "_features", no_search)
    axis = np.arange(9) * .20
    sparse = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    with pytest.raises(GeometryRejected, match="Normal eligibility cannot meet 55%") as failure:
        register_geometry(sparse, sparse)
    report = failure.value.report
    assert not report["accepted"] and "coarse_poses" not in report
    for direction in ("source_to_target", "target_to_source"):
        assert report["normal_eligibility"][direction] == {
            "eligible_check_samples": 0, "check_samples": 243,
            "eligible_destination_fit_samples": 0, "destination_fit_samples": 486, "overlap_ceiling": 0.,
        }


def test_partial_normal_ceiling_uses_all_withheld_samples(monkeypatch):
    def no_search(*args, **kwargs):
        pytest.fail("Pose search cannot overcome the normal eligibility ceiling")

    monkeypatch.setattr(geometry, "_features", no_search)
    axis = np.arange(9) * .20
    sparse = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    rng = np.random.default_rng(42)
    target = _ellipsoid(rng, [.32, .40, .55], [3, 0, 0], 3500)
    source = np.vstack((target[::12], sparse))
    with pytest.raises(GeometryRejected, match="ceiling: source_to_target") as failure:
        register_geometry(source, target)
    info = failure.value.report["normal_eligibility"]
    forward = info["source_to_target"]
    assert 0 < forward["overlap_ceiling"] < geometry.MIN_OVERLAP
    assert forward["overlap_ceiling"] == forward["eligible_check_samples"] / forward["check_samples"]
    assert info["target_to_source"]["overlap_ceiling"] >= geometry.MIN_OVERLAP


def test_normal_support_excludes_all_withheld_cells():
    axis = np.arange(21) * .05
    raw = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    fit, check, support = geometry._split(raw, np.random.default_rng(42))
    assert len(fit) == geometry.FIT_LIMIT and len(check) == geometry.CHECK_LIMIT
    assert len(support) + len(check) == len(raw)
    np.testing.assert_array_equal(fit, support[:len(fit)])
    assert not (set(map(tuple, support)) & set(map(tuple, check)))
    marks = raw[[0, 1200, 3456, 9000]]
    _, manual_check, manual_support = geometry._split(raw, np.random.default_rng(42), marks)
    assert len(manual_check) == len(check)
    assert cKDTree(marks).query(manual_check)[0].min() > geometry.MANUAL_HOLDOUT_RADIUS
    assert not (set(map(tuple, manual_support)) & set(map(tuple, manual_check)))


def test_misleading_nearby_surfaces_fail_normal_consistent_overlap():
    # Narrow patches are within the verifier distance in both directions,
    # but their normals disagree at two of four otherwise matching sites.
    xx, yy = np.mgrid[-3:4, -3:4] * .015
    patch = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    centers = np.array([[0, 0, 0], [.8, .2, 0], [.2, 1, .7], [.7, .8, -.3]])

    def samples(patches):
        fit = np.concatenate([center + p[::2] for center, p in zip(centers, patches)])
        check = np.concatenate([center + p[1::2] for center, p in zip(centers, patches)])
        tree = cKDTree(fit)
        return tree, *geometry._normals(tree, fit), check, *geometry._normals(tree, check)

    source = samples([patch] * 4)
    target = samples([patch] * 2 + [patch[:, [2, 1, 0]]] * 2)
    checks = geometry._validate(np.eye(4), source, target)
    for a, b, direction in ((source, target, "source_to_target"), (target, source, "target_to_source")):
        assert np.all(a[5]) and np.all(b[2])
        assert np.all(b[0].query(a[3])[0] < geometry.CHECK_GATE)
        assert checks[direction]["overlap"] == .50 < geometry.MIN_OVERLAP

    # Invalid source normals must still count in the denominator.
    masked = (*source[:5], source[5] & (np.arange(len(source[5])) % 2 == 0))
    assert geometry._validate(np.eye(4), masked, target)["source_to_target"]["overlap"] == .25


def test_geometry_rejects_unrelated_surfaces():
    rng = np.random.default_rng(3)
    source = _ellipsoid(rng, [.3, .46, .22], [0, 0, 0], 3500)
    target = np.concatenate([_ellipsoid(rng, [.19, .21, .26], center, 1500)
                             for center in [[0, 0, 0], [1, 0, .2], [0, 1.1, .4], [-1, 0, 0]]])
    with pytest.raises(GeometryRejected, match="coarse pose|bidirectional surface overlap"):
        register_geometry(source, target)


def test_geometry_rejects_competing_rotation_of_repeated_shape():
    rng = np.random.default_rng(21)
    base = np.concatenate([_ellipsoid(rng, size, center, 2300) for size, center in (
        ([.29, .22, .26], [-.60, .12, -.44]), ([.21, .36, .29], [-.86, .49, -.09]),
        ([.30, .18, .16], [-.37, -.11, -.09]))])
    symmetry = np.array([-1, 1, -1])
    source = np.vstack((base, base * symmetry))
    T = _pose()
    target = source @ T[:3, :3].T + T[:3, 3] + rng.normal(0, .002, source.shape)
    with pytest.raises(GeometryRejected, match="Ambiguous geometry") as failure:
        register_geometry(source, target)
    assert failure.value.report["validation"]["observable"]
    assert failure.value.report["alternate_poses"][0]["validation"]["source_to_target"]["overlap"] > .70


def test_pairwise_geometry_mode_integrates_with_results_and_validation(tmp_path, monkeypatch):
    T = _pose()
    _capture(tmp_path, REF, np.eye(4), 1, 180)
    _capture(tmp_path, MOV, T, -1, 80)

    def no_tags(*args, **kwargs):
        pytest.fail("Geometry pairwise mode accessed the tag pipeline")

    with TestClient(studio.create_app(tmp_path)) as client:
        monkeypatch.setattr(studio, "extract", no_tags)
        assert client.post("/api/jobs", headers=ORIGIN, json={
            "source": MOV, "target": REF, "mode": "apriltag", "manual_start": None,
        }).status_code == 400  # marker registry is empty
        res = client.post("/api/jobs", headers=ORIGIN, json={
            "source": MOV, "target": REF, "mode": "geometry",
        })
        assert res.status_code == 200, res.text
        jid = res.json()["id"]
        until = monotonic() + 30
        while monotonic() < until:
            state = client.get(f"/api/jobs/{jid}").json()
            if state["state"] in ("complete", "failed"):
                break
            sleep(.05)
        assert state["state"] == "complete", state
        assert state["alignment"]["mode"] == "geometry"
        assert state["files"] == ["target.ply", "source-aligned.ply", "alignment.json"]
        align = client.get(f"/api/jobs/{jid}/files/alignment.json").json()
        assert align["source"] == MOV and align["target"] == REF and align["mode"] == "geometry"
        results = client.get("/api/results").json()
        assert any(r["id"] == jid and r["kind"] == "pairwise" and r["ready_for_export"] for r in results)
