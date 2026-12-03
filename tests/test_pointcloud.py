import numpy as np
import pytest
from scanmerge3d.pointcloud import backproject, VERTEX


def test_depth_axes_color_and_confidence():
    depth = np.array([[2.,2.],[np.nan,1.]])
    confidence = np.array([[2,1],[2,2]], dtype=np.uint8)
    rgb = np.array([[[255,0,0],[0,255,0]],[[1,2,3],[0,0,255]]], dtype=np.uint8)
    K = np.array([[2.,0,0],[0,2.,0],[0,0,1.]])
    T = np.eye(4)
    T[:3,3] = [1,2,3]
    vertices = backproject(depth, confidence, rgb, K, T, stride=1)
    assert vertices.dtype == VERTEX
    assert len(vertices) == 2
    assert np.allclose([vertices["x"],vertices["y"],vertices["z"]], [[1,1.5],[2,1.5],[1,2]])
    assert vertices["red"].tolist() == [255,0]
    assert vertices["blue"].tolist() == [0,255]


def test_depth_reject_shape():
    with pytest.raises(ValueError):
        backproject(np.ones((2,2)), np.ones((1,2)), np.ones((2,2,3)), np.eye(3), np.eye(4))
