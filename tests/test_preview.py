import json
import cv2
import numpy as np
import pytest
from scanmerge3d.pointcloud import VERTEX
from scanmerge3d.preview import estimate_bounds, sample_capture, sample_ply

def test_bounded_preview(tmp_path):
    p=tmp_path/"cloud.ply"
    v=np.zeros(10,dtype=VERTEX);v["x"]=np.arange(10)
    p.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 10\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"+v.tobytes())
    assert np.frombuffer(sample_ply(p,3),dtype=VERTEX)["x"].tolist()==[0,3,6]
    with p.open("ab") as f:f.write(b"x")
    with pytest.raises(ValueError,match="count"):sample_ply(p)


@pytest.mark.parametrize("schema_version", [1, 2])
def test_capture_preview_and_bounds(tmp_path, schema_version):
    cap=tmp_path/"demo.scanmerge"
    frame_parent=cap if schema_version==1 else cap/"segment_000000"
    frame=frame_parent/"frame_00000000"
    frame.mkdir(parents=True)
    (cap/"manifest.json").write_text(json.dumps({"schema_version":schema_version,"session_id":"demo","state":"complete","frame_count":1}))
    cv2.imwrite(str(frame/"rgb.jpg"),np.full((32,32,3),200,dtype=np.uint8))
    np.full((16,16),1.5,dtype="<f4").tofile(frame/"depth.f32le")
    np.full((16,16),2,dtype=np.uint8).tofile(frame/"confidence.u8")
    (frame/"frame.json").write_text(json.dumps({
        "index":0,"timestamp_s":1.0,"rgb_width":32,"rgb_height":32,
        "intrinsics":[[40.,0,16.],[0,40.,16.],[0,0,1.]],
        "T_arkit_camera":np.eye(4).tolist(),
        "depth":{"file":"depth.f32le","width":16,"height":16,"bytes_per_pixel":4},
        "confidence":{"file":"confidence.u8","width":16,"height":16,"bytes_per_pixel":1},
    }))
    raw=sample_capture(cap,limit=20)
    pts=np.frombuffer(raw,dtype=VERTEX)
    assert len(pts)==20
    assert np.allclose(pts["z"],-1.5,atol=1e-5)
    bounds=estimate_bounds([cap],margin_m=0.1)
    assert len(bounds)==6 and bounds[2]<-1.5 and bounds[5]>-1.5
