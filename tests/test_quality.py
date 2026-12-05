import json
import pytest
from scanmerge3d.quality import inspect_capture

def test_capture_quality(tmp_path):
    (tmp_path/"manifest.json").write_text(json.dumps({"schema_version":2,"session_id":"fixture","state":"complete","frame_count":3}))
    for i,ts in enumerate([1.,2.,6.]):
        p=tmp_path/"segment_000000"/f"frame_{i:08d}"
        p.mkdir(parents=True)
        (p/"frame.json").write_text(json.dumps({"timestamp_s":ts,"quality":{"mode":"timed","sharpness":5,"speed_m_s":1,"angular_speed_deg_s":5}}))
        (p/"apriltags.json").write_text(json.dumps({"family":"tag36h11","detections":[{"id":1},{"id":2},{"id":2}]}))
    r=inspect_capture(tmp_path)
    assert r["tag_frame_counts"]=={1:3}
    assert r["tags_seen_at_least_three_times"]==[1]
    assert r["gap_count_over_2_5_s"]==1
    assert r["low_detail_saved_frames"]==3
    assert r["fast_motion_saved_frames"]==3
    assert not r["geometry_validated"]

def test_bad_timestamp(tmp_path):
    (tmp_path/"manifest.json").write_text(json.dumps({"schema_version":1,"session_id":"fixture","state":"complete","frame_count":1}))
    p=tmp_path/"frame_00000000";p.mkdir()
    (p/"frame.json").write_text('{"timestamp_s":"nan"}')
    with pytest.raises(ValueError,match="timestamp"):
        inspect_capture(tmp_path)
