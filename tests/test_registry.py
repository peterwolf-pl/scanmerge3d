import pytest
from scanmerge3d.registry import Registry

def test_persistent_unique_marker(tmp_path):
    p=tmp_path/"markers.sqlite3"
    r=Registry(p)
    r.save(12,.075,floor="0",room="Print workshop",x_m=1.2)
    r.save(12,.0749,room="Print workshop",x_m=1.3)
    saved=Registry(p).as_capture_registry()
    assert len(saved["markers"])==1
    assert saved["markers"][0]["measured_size_m"]==.0749
    assert saved["markers"][0]["x_m"]==1.3

def test_invalid_marker(tmp_path):
    r=Registry(tmp_path/"markers.sqlite3")
    for tag,size in [(587,.075),(1,float("nan")),(1,.001)]:
        with pytest.raises(ValueError):
            r.save(tag,size)
