import ezdxf
import pytest
from scanmerge3d.cad import read_plan

def test_metric_plan_and_block(tmp_path):
    doc=ezdxf.new()
    doc.header["$INSUNITS"]=4
    doc.modelspace().add_line((1000,2000),(4000,2000),dxfattribs={"layer":"WALLS"})
    block=doc.blocks.new("door")
    block.add_line((0,0),(0,1000))
    doc.modelspace().add_blockref("door",(4000,2000),dxfattribs={"layer":"DOORS"})
    p=tmp_path/"plan.dxf";doc.saveas(p)
    plan=read_plan(p)
    assert plan["bounds"]==pytest.approx([1,2,4,3])
    assert plan["layers"]==["DOORS","WALLS"]

def test_unknown_units(tmp_path):
    doc=ezdxf.new()
    doc.header["$INSUNITS"]=0
    doc.modelspace().add_line((0,0),(100,0))
    p=tmp_path/"plan.dxf";doc.saveas(p)
    with pytest.raises(ValueError,match="units"):
        read_plan(p)
    assert read_plan(p,.01)["bounds"]==pytest.approx([0,0,1,0])
