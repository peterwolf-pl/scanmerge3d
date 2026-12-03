import cv2
import numpy as np
import pytest
from scanmerge3d.markers import dictionary, marker_cells, write_sheet
from scanmerge3d.registration import align_tags, transform_points


def test_real_tag_decoding():
    for tag in [0, 42, 586]:
        image = np.kron((~marker_cells(tag)).astype('uint8')*255, np.ones((24,24), dtype='uint8'))
        image = np.pad(image, 48, constant_values=255)
        _, ids, _ = cv2.aruco.ArucoDetector(dictionary()).detectMarkers(image)
        assert ids.ravel().tolist() == [tag]
    with pytest.raises(ValueError):
        marker_cells(587)


def test_pdf_registry(tmp_path):
    import json
    p = tmp_path / 'tags.pdf'
    r = write_sheet(p, range(20), 75)
    assert p.read_bytes().startswith(b'%PDF')
    assert len(json.loads(r.read_text())['markers']) == 20
    with pytest.raises(FileExistsError):
        write_sheet(p, [0], 75)
    with pytest.raises(ValueError):
        write_sheet(tmp_path/'duplicate.pdf', [0,0], 75)


def test_registration_outlier():
    square = np.array([[0,0,0],[.1,0,0],[.1,.1,0],[0,.1,0]])
    source = {str(i): square + [i*.4, (i%2)*.7, i*.2] for i in range(5)}
    T = np.eye(4)
    T[:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
    T[:3,3] = [2,-1,.3]
    target = {k: transform_points(T, p) for k,p in source.items()}
    target['4'] += [1,1,1]
    result = align_tags(source, target)
    assert result['rejected_ids'] == ['4']
    assert np.allclose(result['T_target_source'], T, atol=1e-10)
    assert result['inlier_rmse_m'] < 1e-10


def test_reject_insufficient_or_scaled():
    square = np.array([[0,0,0],[.1,0,0],[.1,.1,0],[0,.1,0]])
    source = {str(i): square + [i,0,0] for i in range(3)}
    with pytest.raises(ValueError):
        align_tags({'0':square}, source)
    with pytest.raises(ValueError):
        align_tags(source, {k: p*2 for k,p in source.items()})
