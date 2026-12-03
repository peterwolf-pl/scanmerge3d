"""Export full-resolution room GLBs to a local Cartesian 3D Tiles 1.1 tree."""
import argparse
import json
import re
import shutil
from pathlib import Path
from uuid import uuid4
import numpy as np
from .tiles import atomic_json,sha

# Same +90 degree rotation about X that 3D Tiles applies to y-up glTF.
Y_TO_Z=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
NAME=re.compile(r"tile-\d+-\d+-\d+-lod0\.glb")

def z_bounds(bounds):
    b=np.asarray(bounds,float)
    if b.shape!=(2,3) or not np.isfinite(b).all() or np.any(b[1]<b[0]):
        raise ValueError("Invalid tile bounds")
    return np.array([[b[0,0],-b[1,2],b[0,1]],[b[1,0],-b[0,2],b[1,1]]])

def box(bounds):
    lo,hi=np.asarray(bounds,float)
    c=(lo+hi)/2
    # Slight padding for flat geometry and float32 position rounding.
    h=np.maximum((hi-lo)/2,1e-5)+1e-5
    return [*c,h[0],0.,0.,0.,h[1],0.,0.,0.,h[2]]

def hierarchy(records):
    """Spatial median splits; internal nodes have no substitute geometry."""
    if not records: raise ValueError("No room tiles")
    lo=np.min([b[0] for _,b in records],axis=0)
    hi=np.max([b[1] for _,b in records],axis=0)
    bounds=np.array([lo,hi])
    node={"boundingVolume":{"box":box(bounds)},"refine":"REPLACE"}
    if len(records)==1:
        node.update(geometricError=0.,content={"uri":records[0][0]})
    else:
        axis=int(np.argmax(hi-lo))
        ordered=sorted(records,key=lambda item:(float(np.mean(item[1][:,axis])),item[0]))
        mid=len(ordered)//2
        node.update(geometricError=max(.001,float(np.linalg.norm(hi-lo))),
                    children=[hierarchy(ordered[:mid]),hierarchy(ordered[mid:])])
    return node

def export(source,output):
    source,output=Path(source).resolve(),Path(output).resolve()
    if output.exists() or output==source or source in output.parents:
        raise ValueError("Use a new directory outside the source scene")
    data=json.loads((source/"scene.json").read_text())
    if data.get("schema_version")!=1 or data.get("format")!="scanmerge-streaming-catalogue":
        raise ValueError("Expected ScanMerge streaming room catalogue")
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=output.parent/("."+output.name+"-"+uuid4().hex);stage.mkdir()
    records=[];seen=set()
    try:
        (stage/"content").mkdir()
        for tile in data["tiles"]:
            levels=[l for l in tile["levels"] if l["level"]==0]
            if len(levels)!=1: raise ValueError("Expected exactly one archival tile level")
            level=levels[0];name=level["uri"]
            if not NAME.fullmatch(name) or name in seen: raise ValueError("Invalid tile asset")
            seen.add(name)
            path=source/name
            if path.is_symlink() or path.stat().st_size!=level["bytes"] or sha(path)!=level["sha256"]:
                raise ValueError("Asset integrity mismatch")
            dst=stage/"content"/name;shutil.copyfile(path,dst)
            if sha(dst)!=level["sha256"]: raise ValueError("Copied asset checksum mismatch")
            records.append(("content/"+name,z_bounds(tile["bounds_m"])))
        root=hierarchy(records)
        # GLB node translations are already in the Y-up reference frame.
        # The runtime Y->Z rotation handles content; bounds alone need conversion.
        result={"asset":{"version":"1.1"},"geometricError":root["geometricError"],"root":root}
        atomic_json(stage/"tileset.json",result)
        atomic_json(stage/"scanmerge-provenance.json",{
            "source_scene_sha256":sha(source/"scene.json"),"reference":data["reference"],
            "coordinates":"local Cartesian meters, Z up; not georeferenced",
            "T_tiles_reference":np.block([[Y_TO_Z,np.zeros((3,1))],[np.zeros((1,3)),np.ones((1,1))]]).tolist(),
            "lod_policy":"full-resolution leaf content only; internal hierarchy without geometry",
            "conformance_tested":False})
        stage.rename(output)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();export(a.source,a.output)

if __name__=="__main__": main()
