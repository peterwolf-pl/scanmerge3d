import numpy as np
import pytest
from scanmerge3d.pointcloud import VERTEX
from scanmerge3d.preview import sample_ply

def test_bounded_preview(tmp_path):
    p=tmp_path/"cloud.ply"
    v=np.zeros(10,dtype=VERTEX);v["x"]=np.arange(10)
    p.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 10\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"+v.tobytes())
    assert np.frombuffer(sample_ply(p,3),dtype=VERTEX)["x"].tolist()==[0,3,6]
    with p.open("ab") as f:f.write(b"x")
    with pytest.raises(ValueError,match="count"):sample_ply(p)
