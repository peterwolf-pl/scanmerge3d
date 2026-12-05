import numpy as np
import pytest
from scanmerge3d.fusion import Volume
from scanmerge3d.fusion_metal import MetalTSDFClient, metal_capability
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
