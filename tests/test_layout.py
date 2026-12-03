import pytest
from scanmerge3d.layout import frame_directories

def test_segment_layout(tmp_path):
    for segment, frame in [(0,0),(0,1),(1,2)]:
        (tmp_path / f"segment_{segment:06d}" / f"frame_{frame:08d}").mkdir(parents=True)
    (tmp_path / "segment_000001" / ".frame_00000003.tmp").mkdir()
    result = frame_directories(tmp_path, {"schema_version":2,"state":"complete","frame_count":3})
    assert [p.name for p in result] == [f"frame_{i:08d}" for i in range(3)]

def test_duplicate_frame(tmp_path):
    for segment in range(2):
        (tmp_path / f"segment_{segment:06d}" / "frame_00000000").mkdir(parents=True)
    with pytest.raises(ValueError, match="duplicate"):
        frame_directories(tmp_path, {"schema_version":2})

def test_legacy(tmp_path):
    (tmp_path / "frame_00000000").mkdir()
    assert len(frame_directories(tmp_path, {"schema_version":1})) == 1
    with pytest.raises(ValueError, match="Mixed"):
        frame_directories(tmp_path, {"schema_version":2})
