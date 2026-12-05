"""Read local DXF modelspace into metric XY display polylines.

Original CAD is immutable; this is a planar reference, not survey geometry.
"""
import math
from pathlib import Path
import ezdxf
from ezdxf.path import make_path

# DXF $INSUNITS codes; unsupported/unitless drawings require explicit override.
UNITS = {1:.0254, 2:.3048, 4:.001, 5:.01, 6:1., 7:1000., 8:2.54e-8,
         9:2.54e-5, 10:.9144, 13:1e-6, 14:.1}
SUPPORTED = {"LINE","LWPOLYLINE","POLYLINE","ARC","CIRCLE","ELLIPSE","SPLINE"}

def read_plan(path, unit_override=None, max_vertices=250000):
    doc = ezdxf.readfile(Path(path))
    units = int(doc.header.get("$INSUNITS",0))
    scale = UNITS.get(units) if unit_override is None else float(unit_override)
    if scale is None or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Unknown drawing units; specify meters per drawing unit")
    polylines, skipped = [], {}
    count = 0
    bounds = [math.inf,math.inf,-math.inf,-math.inf]

    def visit(entity, depth=0, inherited_layer=None):
        nonlocal count
        typ = entity.dxftype()
        layer = entity.dxf.get("layer","0")
        if layer == "0" and inherited_layer is not None:
            layer = inherited_layer
        if typ == "INSERT":
            if depth >= 8:
                raise ValueError("Nested block depth exceeds limit")
            inserts = entity.multi_insert() if entity.mcount > 1 else [entity]
            for insert in inserts:
                for child in insert.virtual_entities():
                    visit(child, depth+1, layer)
            return
        if typ not in SUPPORTED:
            skipped[typ] = skipped.get(typ,0)+1
            return
        try:
            path = make_path(entity)
            # Approximate curves at a 2 mm display tolerance in metric units.
            points = []
            for v in path.flattening(distance=.002/scale, segments=8):
                x,y = float(v.x)*scale,float(v.y)*scale
                if not math.isfinite(x) or not math.isfinite(y):
                    raise ValueError("Invalid CAD coordinate")
                points.append([x,y])
                count += 1
                if count > max_vertices:
                    raise OverflowError("Plan exceeds display vertex budget")
        except (TypeError,NotImplementedError):
            skipped[typ] = skipped.get(typ,0)+1
            return
        if len(points)<2:
            return
        for x,y in points:
            bounds[0]=min(bounds[0],x); bounds[1]=min(bounds[1],y)
            bounds[2]=max(bounds[2],x); bounds[3]=max(bounds[3],y)
        polylines.append({"layer":layer,"points":points})

    for entity in doc.modelspace():
        visit(entity)
    if not polylines:
        raise ValueError("No supported modelspace geometry")
    return {"units":"m","source_units_code":units,"meters_per_unit":scale,
            "bounds":bounds,"layers":sorted({p["layer"] for p in polylines}),
            "polylines":polylines,"skipped":skipped,"vertices":count,
            "coordinate_status":"CAD prior; not surveyed"}
