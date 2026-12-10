import numpy as np
import pytest
from scanmerge3d.capture import projection, estimate_tag, triangulate


def test_arkit_projection_and_triangulation():
    K = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1.]])
    points = np.array([[-.05,.05,-2],[.05,.05,-2],[.05,-.05,-2],[-.05,-.05,-2]])
    views = []
    for x in [-.25, 0, .25, .4]:
        T = np.eye(4)
        T[0,3] = x
        P = projection(K, T)
        q = (P @ np.c_[points, np.ones(4)].T).T
        views.append((P, q[:,:2] / q[:,2:], T[:3,3]))
    reconstructed, quality = estimate_tag(views, .1)
    assert np.allclose(reconstructed, points, atol=1e-9)
    assert quality["max_reprojection_px"] < 1e-8
    with pytest.raises(ValueError, match="size"):
        estimate_tag(views, .2)


def test_reject_no_baseline():
    P = projection(np.eye(3), np.eye(4))
    with pytest.raises(ValueError, match="baseline"):
        triangulate([(P, [0,0], np.zeros(3))] * 3)


def test_reject_non_rigid_pose():
    T = np.eye(4)
    T[0,0] = 2
    with pytest.raises(ValueError):
        projection(np.eye(3), T)


def test_ransac_rejects_outlier_view():
    K = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1.]])
    points = np.array([[-.05,.05,-2],[.05,.05,-2],[.05,-.05,-2],[-.05,-.05,-2]])
    views = []
    for x in [-.25, 0, .25, .4]:
        T = np.eye(4)
        T[0,3] = x
        P = projection(K, T)
        q = (P @ np.c_[points, np.ones(4)].T).T
        views.append((P, q[:,:2] / q[:,2:], T[:3,3]))
    # Corrupt one view with a large 50 px outlier; consensus should still reconstruct accurately.
    P_bad, xy_bad, c_bad = views[0]
    noisy_views = [(P_bad, xy_bad + np.array([[50.0, -30.0]] * 4), c_bad)] + views[1:]
    reconstructed, quality = estimate_tag(noisy_views, .1)
    assert np.allclose(reconstructed, points, atol=1e-9)
    assert quality["views"] == 3
    assert quality["total_views"] == 4


def test_metric_square_fallback_recovers_small_baseline_with_jitter():
    K = np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 720.0], [0.0, 0.0, 1.0]])
    sz = 0.0715
    h = 0.5 * sz
    points = np.array([[-h, h, -1.35], [h, h, -1.35], [h, -h, -1.35], [-h, -h, -1.35]])
    rng = np.random.default_rng(7)
    views, ip = [], []
    for x in np.linspace(-0.06, 0.06, 10):
        T = np.eye(4)
        T[0, 3] = float(x)
        P = projection(K, T)
        q = (P @ np.c_[points, np.ones(4)].T).T
        xy = q[:, :2] / q[:, 2:] + rng.normal(0.0, 1.5, size=(4, 2))
        views.append((P, xy, T[:3, 3]))
        ip.append((K, T))
    reconstructed, quality = estimate_tag(views, sz, max_error_px=4.5, intrinsics_poses=ip)
    assert quality["views"] >= 5
    edges = np.linalg.norm(np.array(reconstructed) - np.roll(reconstructed, 1, axis=0), axis=1)
    assert np.allclose(edges, sz, atol=1e-4)
    assert np.max(np.abs(np.array(reconstructed) - points)) < 0.025
