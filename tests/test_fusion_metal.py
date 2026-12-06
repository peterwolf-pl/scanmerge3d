import json
import numpy as np
import pytest
from scanmerge3d.fusion import Volume
from scanmerge3d.fusion_metal import (
    POLICIES,
    MetalBudgetError,
    MetalError,
    MetalSettings,
    MetalTSDFClient,
    _working_limit,
    metal_capability,
)
from scanmerge3d.tiles import run
from test_tiles import fixture


def test_metal_tsdf_parity_and_8mm_tiles(tmp_path):
    cap = metal_capability()
    if not cap["available"]:
        pytest.skip("Metal GPU TSDF worker unavailable on this host")

    yy, xx = np.mgrid[0:128, 0:160]
    depth = (1.1 + 0.001 * xx + 0.0015 * yy).astype(np.float32)
    conf = np.full((128, 160), 2, dtype=np.uint8)
    K = np.array([[160.0, 0.0, 79.43], [0.0, 160.0, 63.37], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[0, 3] = 0.04

    v_cpu = Volume([-0.24, -0.24, -1.35], [0.24, 0.24, -0.80], voxel=0.008)
    for _ in range(3):
        v_cpu.integrate(depth, conf, K, T, (160, 128))

    v_gpu = Volume([-0.24, -0.24, -1.35], [0.24, 0.24, -0.80], voxel=0.008)
    with MetalTSDFClient() as client:
        client.register_frame(1, depth, conf)
        client.integrate_into_volume(v_gpu, [(1, K, T, 160, 128, 160, 128)] * 3)

    both = (v_cpu.weights >= 2.0) & (v_gpu.weights >= 2.0)
    assert int(both.sum()) > 1000
    assert float(np.max(np.abs(v_cpu.values[both] - v_gpu.values[both]))) < 2e-5

    src = tmp_path / "synthetic.scanmerge"
    fixture(src)
    out_metal = tmp_path / "tiles_metal"
    out_cpu = tmp_path / "tiles_cpu"
    res_m = run([src], out_metal, [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92], voxel=0.01, cells=48, backend="metal")
    res_c = run([src], out_cpu, [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92], voxel=0.01, cells=48, backend="cpu")
    assert res_m["backend"] == "metal"
    assert res_c["backend"] == "cpu"
    assert res_m["triangles"] > 0
    assert abs(res_m["triangles"] - res_c["triangles"]) <= max(12, int(res_c["triangles"] * 0.02))


def test_metal_settings_and_pressure_budget():
    assert POLICIES == ("Automatic", "Conservative", "Balanced", "Performance", "Custom")
    with pytest.raises(ValueError):
        MetalSettings(policy="Unknown")
    with pytest.raises(ValueError):
        MetalSettings(policy="Custom", budget_mib=None)
    with pytest.raises(ValueError):
        MetalSettings(policy="Custom", budget_mib=0)
    with pytest.raises(ValueError):
        MetalSettings(policy="Balanced", budget_mib=64.0)
    with pytest.raises(ValueError):
        MetalSettings(timeout_s=0)

    caps = {"recommended_working_set": 16 * (1 << 30), "physical_memory": 16 * (1 << 30)}
    norm = _working_limit(MetalSettings("Balanced"), caps, 1)
    warn = _working_limit(MetalSettings("Balanced"), caps, 2)
    crit = _working_limit(MetalSettings("Balanced"), caps, 4)
    cons = _working_limit(MetalSettings("Conservative"), caps, 1)
    perf = _working_limit(MetalSettings("Performance"), caps, 1)
    custom = _working_limit(MetalSettings("Custom", budget_mib=32.0), caps, 1)
    assert cons < norm < perf
    assert warn == norm // 2
    assert crit == norm // 8
    assert custom == 32 * (1 << 20)

    small_caps = {"recommended_working_set": 4 * (1 << 30), "physical_memory": 8 * (1 << 30)}
    assert _working_limit(MetalSettings("Automatic"), small_caps, 1) == _working_limit(MetalSettings("Conservative"), small_caps, 1)


def test_metal_lru_eviction_multibatch_and_bounded_budget(tmp_path):
    cap = metal_capability()
    if not cap["available"]:
        pytest.skip("Metal GPU TSDF worker unavailable on this host")

    # Use 12 frames with 256x192 depth+conf (~245 KiB each, ~262 KiB page-rounded).
    # With a 2 MiB Custom budget (~7 frames max including tile workspace), LRU eviction
    # and multi-batch integration must trigger while keeping exact parity with CPU.
    src = tmp_path / "many.scanmerge"
    src.mkdir()
    n_frames = 12
    (src / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "session_id": "many-frames", "state": "complete", "frame_count": n_frames,
    }))
    K = [[160.0, 0.0, 127.5], [0.0, 160.0, 95.5], [0.0, 0.0, 1.0]]
    yy, xx = np.mgrid[0:192, 0:256]
    depth = (1.0 + 0.0005 * xx + 0.0005 * yy).astype("<f4")
    conf = np.full((192, 256), 2, dtype="u1")
    for i in range(n_frames):
        f = src / f"frame_{i:08d}"
        f.mkdir()
        depth.tofile(f / "depth.f32le")
        conf.tofile(f / "confidence.u8")
        T = np.eye(4)
        T[0, 3] = 0.01 * (i % 3)
        (f / "frame.json").write_text(json.dumps({
            "intrinsics": K, "T_arkit_camera": T.tolist(),
            "rgb_width": 256, "rgb_height": 192,
            "depth": {"file": "depth.f32le", "width": 256, "height": 192, "bytes_per_pixel": 4},
            "confidence": {"file": "confidence.u8", "width": 256, "height": 192, "bytes_per_pixel": 1},
        }))

    res_m = run(
        [src], tmp_path / "out_metal", [-0.16, -0.16, -1.10, 0.16, 0.16, -0.90],
        voxel=0.02, cells=16, backend="metal",
        metal_settings=MetalSettings(policy="Custom", budget_mib=2.0),
    )
    res_c = run(
        [src], tmp_path / "out_cpu", [-0.16, -0.16, -1.10, 0.16, 0.16, -0.90],
        voxel=0.02, cells=16, backend="cpu",
    )
    assert res_m["backend"] == "metal"
    assert res_m["triangles"] > 0
    assert abs(res_m["triangles"] - res_c["triangles"]) <= max(4, int(res_c["triangles"] * 0.02))
    tel = res_m["metal_telemetry"]
    assert tel["evictions"] > 0
    assert tel["batches"] > 1
    assert tel["peak_resource_bytes"] <= tel["effective_budget_bytes"]


def test_metal_timeout_restart_and_cpu_fallback(tmp_path, monkeypatch):
    src = tmp_path / "synthetic.scanmerge"
    fixture(src)

    # 1) Tiny Custom budget triggers MetalBudgetError: strict 'metal' fails closed,
    #    while 'auto' falls back cleanly to CPU with explicit per-tile provenance.
    cap = metal_capability()
    if cap["available"]:
        with pytest.raises(MetalBudgetError):
            run(
                [src], tmp_path / "strict_budget_fail", [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92],
                voxel=0.02, cells=8, backend="metal",
                metal_settings=MetalSettings(policy="Custom", budget_mib=0.01),
            )
        fb = run(
            [src], tmp_path / "auto_budget_fallback", [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92],
            voxel=0.02, cells=8, backend="auto",
            metal_settings=MetalSettings(policy="Custom", budget_mib=0.01),
        )
        assert fb["backend"] == "metal_with_cpu_fallback"
        assert fb["triangles"] > 0
        assert fb["metal_telemetry"]["fallback_count"] == len(fb["tiles"])
        assert all(t["backend"] == "cpu" and t.get("fallback_reason") for t in fb["tiles"])

    # 2) Simulated worker crash/timeout mid-tile: restart recovers and completes on Metal
    #    when retry succeeds, or falls back to CPU under backend='auto' when retry also fails.
    if cap["available"]:
        orig_acc = MetalTSDFClient.accumulate
        calls = {"n": 0}

        def fail_once(self, vol, views, min_confidence):
            calls["n"] += 1
            if calls["n"] == 1:
                self.close()
                raise MetalError("Simulated Metal worker request deadline exceeded")
            return orig_acc(self, vol, views, min_confidence)

        monkeypatch.setattr(MetalTSDFClient, "accumulate", fail_once)
        rec = run(
            [src], tmp_path / "restart_recover", [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92],
            voxel=0.02, cells=8, backend="metal",
        )
        assert rec["backend"] == "metal"
        assert rec["triangles"] > 0
        assert rec["metal_telemetry"]["restarts"] == 1

        def always_fail(self, vol, views, min_confidence):
            self.close()
            raise MetalError("Simulated persistent worker failure")

        monkeypatch.setattr(MetalTSDFClient, "accumulate", always_fail)
        fb2 = run(
            [src], tmp_path / "restart_then_fallback", [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92],
            voxel=0.02, cells=8, backend="auto",
        )
        assert fb2["backend"] == "metal_with_cpu_fallback"
        assert fb2["triangles"] > 0
        assert fb2["metal_telemetry"]["restarts"] >= 1
        assert fb2["metal_telemetry"]["fallback_count"] >= 1
