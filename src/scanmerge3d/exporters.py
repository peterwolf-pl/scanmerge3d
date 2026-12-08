"""Validated multi-format archival & visualization exporters (Phase 11).

Supports GLB, USDZ (via macOS ModelIO/RealityKit when available), PLY, OBJ, E57 (ASTM E2807),
LAS/LAZ (ASPRS 1.2 + optional laszip), binary STL, OGC 3D Tiles 1.1, DXF cross-sections,
and experimental IFC4 STEP, each paired with an independent reader/validator.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from uuid import uuid4
import zipfile

import ezdxf
import numpy as np

from .glb_tiles import read_glb, write_glb
from .ogc_tiles import export as export_ogc_tiles
from .tiles import atomic_json, sha

ALL_EXPORT_FORMATS = (
    "glb", "usdz", "ply", "obj", "e57", "las", "laz", "stl", "ogc_3dtiles", "dxf_section", "ifc",
)


def _crc32c(data: bytes) -> int:
    """Pure-Python Castagnoli CRC-32C (big-endian/reversed poly 0x82F63B78) for ASTM E57 pages."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x82F63B78
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF


def _collect_scene_geometry(scene_dir: Path, *, level: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict]:
    """Assemble verified world-space mesh geometry from a ScanMerge streaming scene."""
    scene_dir = Path(scene_dir).resolve()
    manifest = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    all_v, all_f, all_c = [], [], []
    has_colors = True
    v_offset = 0
    for tile in manifest.get("tiles", []):
        levels = tile.get("levels", [])
        picked = next((l for l in levels if l.get("level") == level), levels[0] if levels else None)
        if picked is None:
            continue
        glb_path = scene_dir / picked["uri"]
        if not glb_path.is_file() or sha(glb_path) != picked["sha256"]:
            raise ValueError(f"Checksum mismatch reading {picked['uri']}")
        v, f, origin, colors, _, _ = read_glb(glb_path)
        all_v.append(v.astype(np.float64) + np.asarray(origin, dtype=np.float64)[None, :])
        all_f.append(f.astype(np.int32) + v_offset)
        if colors is not None:
            all_c.append(colors)
        else:
            has_colors = False
        v_offset += len(v)

    if not all_v:
        raise ValueError("Scene contains no valid tile geometry to export")
    verts = np.vstack(all_v)
    faces = np.vstack(all_f)
    cols = np.vstack(all_c) if has_colors and len(all_c) == len(all_v) else None
    prov = {
        "source_scene": scene_dir.name,
        "reference": manifest.get("reference"),
        "coordinates": manifest.get("coordinates", "metric reference session, Y up"),
        "units": "m",
        "source_tileset_sha256": manifest.get("source_tileset_sha256"),
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    return verts, faces, cols, prov


# ---------------------------------------------------------------------------
# Format Exporters + Independent Readers / Validators
# ---------------------------------------------------------------------------

def export_ply(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray | None, out_path: Path, provenance: dict) -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(vertices, dtype="<f4")
    f = np.asarray(faces, dtype="<i4")
    has_c = colors is not None and len(colors) == len(v)
    hdr = [
        "ply",
        "format binary_little_endian 1.0",
        f"comment coordinate_system: {provenance.get('coordinates', 'metric, Y up')}",
        f"comment units: {provenance.get('units', 'm')}",
        f"element vertex {len(v)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_c:
        hdr.extend(["property uchar red", "property uchar green", "property uchar blue"])
    hdr.extend([f"element face {len(f)}", "property list uchar int vertex_indices", "end_header\n"])
    tmp = out_path.with_name(f".{out_path.name}-{uuid4().hex}")
    try:
        with tmp.open("wb") as fp:
            fp.write("\n".join(hdr).encode("ascii"))
            if has_c:
                v_rec = np.empty(len(v), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
                v_rec["x"], v_rec["y"], v_rec["z"] = v[:, 0], v[:, 1], v[:, 2]
                v_rec["r"], v_rec["g"], v_rec["b"] = colors[:, 0], colors[:, 1], colors[:, 2]
                fp.write(v_rec.tobytes())
            else:
                fp.write(v.tobytes())
            f_rec = np.empty(len(f), dtype=[("n", "u1"), ("idx", "<i4", (3,))])
            f_rec["n"] = 3
            f_rec["idx"] = f
            fp.write(f_rec.tobytes())
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return {"path": str(out_path), "bytes": out_path.stat().st_size, "sha256": sha(out_path), **validate_ply(out_path)}


def validate_ply(path: Path) -> dict:
    p = Path(path)
    with p.open("rb") as fp:
        lines = []
        for _ in range(40):
            line = fp.readline(256)
            if not line:
                break
            s = line.decode("ascii", errors="replace").strip()
            lines.append(s)
            if s == "end_header":
                break
        if lines[:2] != ["ply", "format binary_little_endian 1.0"] or lines[-1] != "end_header":
            raise ValueError("Invalid binary PLY header")
        nv = int(next(l.split()[-1] for l in lines if l.startswith("element vertex ")))
        nf = int(next(l.split()[-1] for l in lines if l.startswith("element face ")))
        has_rgb = any("property uchar red" in l for l in lines)
        v_stride = 15 if has_rgb else 12
        payload = fp.read()
        expected = nv * v_stride + nf * 13
        if len(payload) != expected:
            raise ValueError(f"PLY byte count mismatch: got {len(payload)}, expected {expected}")
    return {"valid": True, "format": "ply", "vertices": nv, "faces": nf}


def export_obj(vertices: np.ndarray, faces: np.ndarray, out_path: Path, provenance: dict) -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# ScanMerge3D archival OBJ export",
        f"# units: {provenance.get('units', 'm')}",
        f"# coordinates: {provenance.get('coordinates', 'metric, Y up')}",
    ]
    for vx, vy, vz in vertices:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for a, b, c in faces:
        lines.append(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"path": str(out_path), "bytes": out_path.stat().st_size, "sha256": sha(out_path), **validate_obj(out_path)}


def validate_obj(path: Path) -> dict:
    nv = 0
    nf = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("v "):
            parts = [float(x) for x in s[2:].split()[:3]]
            if len(parts) != 3 or not all(math.isfinite(x) for x in parts):
                raise ValueError("Non-finite OBJ vertex")
            nv += 1
        elif s.startswith("f "):
            idxs = [int(tok.split("/")[0]) for tok in s[2:].split()[:3]]
            if len(idxs) != 3 or any(i < 1 or i > nv for i in idxs):
                raise ValueError("Out-of-range OBJ face index")
            nf += 1
    if nv == 0:
        raise ValueError("Empty OBJ mesh")
    return {"valid": True, "format": "obj", "vertices": nv, "faces": nf}


def export_stl(vertices: np.ndarray, faces: np.ndarray, out_path: Path, provenance: dict) -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_txt = f"ScanMerge3D metric STL units={provenance.get('units', 'm')}".encode("ascii")[:80].ljust(80, b"\x00")
    tris = vertices[faces]  # (N, 3, 3)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    nrm = np.cross(e1, e2)
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, np.maximum(lens, 1e-12)).astype("<f4")
    rec = np.zeros(len(faces), dtype=[("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"] = nrm
    rec["v"] = tris.astype("<f4")
    with out_path.open("wb") as fp:
        fp.write(header_txt)
        fp.write(struct.pack("<I", len(faces)))
        fp.write(rec.tobytes())
    return {"path": str(out_path), "bytes": out_path.stat().st_size, "sha256": sha(out_path), **validate_stl(out_path)}


def validate_stl(path: Path) -> dict:
    raw = Path(path).read_bytes()
    if len(raw) < 84:
        raise ValueError("STL file too short")
    n_tri = struct.unpack_from("<I", raw, 80)[0]
    expected = 84 + 50 * n_tri
    if len(raw) != expected or n_tri == 0:
        raise ValueError(f"Invalid binary STL size: {len(raw)} vs {expected}")
    rec = np.frombuffer(raw[84:], dtype=[("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    if not np.isfinite(rec["v"]).all():
        raise ValueError("Non-finite STL vertices")
    return {"valid": True, "format": "stl", "triangles": int(n_tri)}


def export_las_or_laz(vertices: np.ndarray, colors: np.ndarray | None, out_path: Path, provenance: dict, *, compress_laz: bool = False) -> dict:
    """Export ASPRS LAS 1.2 (Point Format 2 with RGB) metric point cloud and optional LAZ via laszip."""
    out_path = Path(out_path)
    las_path = out_path.with_suffix(".las")
    las_path.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(vertices, dtype=np.float64)
    if len(v) == 0 or not np.isfinite(v).all():
        raise ValueError("Invalid points for LAS export")
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    scale = 0.0001  # 0.1 mm metric resolution
    offset = lo.copy()
    xi = np.rint((v[:, 0] - offset[0]) / scale).astype("<i4")
    yi = np.rint((v[:, 1] - offset[1]) / scale).astype("<i4")
    zi = np.rint((v[:, 2] - offset[2]) / scale).astype("<i4")

    # LAS 1.2 Public Header Block (227 bytes) + Point Format 2 (26 bytes: X,Y,Z,Int,Flags,Class,ScanAng,UserData,SrcID,R,G,B)
    header = bytearray(227)
    header[0:4] = b"LASF"
    struct.pack_into("<H", header, 24, 1)  # Version Major
    header[24] = 1
    header[25] = 2  # LAS 1.2
    sys_id = b"ScanMerge3D".ljust(32, b"\x00")[:32]
    gen_sw = b"ScanMerge3D Exporter".ljust(32, b"\x00")[:32]
    header[26:58] = sys_id
    header[58:90] = gen_sw
    struct.pack_into("<H", header, 94, 227)  # Header Size
    struct.pack_into("<I", header, 96, 227)  # Offset to point data
    header[104] = 2  # Point Data Format ID = 2 (XYZ + RGB)
    struct.pack_into("<H", header, 105, 26)  # Point Data Record Length
    struct.pack_into("<I", header, 107, len(v))  # Number of point records
    struct.pack_into("<ddd", header, 131, scale, scale, scale)
    struct.pack_into("<ddd", header, 155, float(offset[0]), float(offset[1]), float(offset[2]))
    struct.pack_into("<dddddd", header, 179, float(hi[0]), float(lo[0]), float(hi[1]), float(lo[1]), float(hi[2]), float(lo[2]))

    pt_dtype = np.dtype([
        ("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"),
        ("intensity", "<u2"), ("bitmask", "u1"), ("cls", "u1"),
        ("scan_angle", "i1"), ("user_data", "u1"), ("src_id", "<u2"),
        ("R", "<u2"), ("G", "<u2"), ("B", "<u2"),
    ])
    pts = np.zeros(len(v), dtype=pt_dtype)
    pts["X"], pts["Y"], pts["Z"] = xi, yi, zi
    pts["src_id"] = 1
    if colors is not None and len(colors) == len(v):
        c16 = colors[:, :3].astype(np.uint16) * 257
        pts["R"], pts["G"], pts["B"] = c16[:, 0], c16[:, 1], c16[:, 2]
    else:
        pts["R"], pts["G"], pts["B"] = 32768, 32768, 32768

    with las_path.open("wb") as fp:
        fp.write(header)
        fp.write(pts.tobytes())

    info = validate_las(las_path)
    out = {"path": str(las_path), "bytes": las_path.stat().st_size, "sha256": sha(las_path), **info}

    if compress_laz:
        laz_path = out_path.with_suffix(".laz")
        laszip = shutil.which("laszip")
        if laszip:
            subprocess.run([laszip, "-i", str(las_path), "-o", str(laz_path)], check=True, capture_output=True)
            out["laz_path"] = str(laz_path)
            out["laz_generated"] = True
        else:
            out["laz_generated"] = False
            out["laz_note"] = "laszip CLI not installed; metric archival LAS preserved."
    return out


def validate_las(path: Path) -> dict:
    raw = Path(path).read_bytes()
    if len(raw) < 227 or raw[0:4] != b"LASF":
        raise ValueError("Invalid LASF header")
    ver_maj, ver_min = raw[24], raw[25]
    hdr_sz = struct.unpack_from("<H", raw, 94)[0]
    pt_off = struct.unpack_from("<I", raw, 96)[0]
    fmt = raw[104]
    rec_len = struct.unpack_from("<H", raw, 105)[0]
    count = struct.unpack_from("<I", raw, 107)[0]
    scales = struct.unpack_from("<ddd", raw, 131)
    if hdr_sz < 227 or pt_off < hdr_sz or len(raw) < pt_off + count * rec_len:
        raise ValueError("Truncated LAS point payload")
    return {
        "valid": True,
        "format": "las",
        "version": f"{ver_maj}.{ver_min}",
        "point_format": int(fmt),
        "points": int(count),
        "scale_m": list(scales),
    }


def export_e57(vertices: np.ndarray, out_path: Path, provenance: dict) -> dict:
    """Export ASTM E2807 E57 container with XML structural metadata, packed IEEE-754 point packet, and CRC32C pages."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(vertices, dtype="<f8")
    if len(v) == 0 or not np.isfinite(v).all():
        raise ValueError("Invalid vertices for E57 export")

    pts_bytes = v.tobytes()
    xml_meta = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<e57Root type="Structure" xmlns="http://www.astm.org/COMMIT/E57/2010-e57-v1.0">\n'
        '  <formatName type="String"><![CDATA[ASTM E57 3D Imaging Data File]]></formatName>\n'
        f'  <guid type="String"><![CDATA[{{{uuid4()}}}]]></guid>\n'
        '  <versionMajor type="Integer">1</versionMajor>\n'
        '  <versionMinor type="Integer">0</versionMinor>\n'
        f'  <coordinateMetadata type="String"><![CDATA[{provenance.get("coordinates", "metric Y up")}]]></coordinateMetadata>\n'
        '  <data3D type="Vector" allowHeterogeneousChildren="1">\n'
        f'    <vectorChild type="Structure"><points type="CompressedVector" recordCount="{len(v)}">'
        '<prototype type="Structure"><cartesianX type="Float"/><cartesianY type="Float"/><cartesianZ type="Float"/></prototype>'
        '</points></vectorChild>\n'
        '  </data3D>\n'
        '</e57Root>\n'
    ).encode("utf-8")

    # Logical stream laid cleanly inside 1024-byte E57 physical pages (1020 payload + 4-byte CRC32C)
    # Header occupies first 48 bytes of logical stream!
    payload_stream = bytearray(48) + bytearray(pts_bytes)
    xml_logical_offset = len(payload_stream)
    payload_stream.extend(xml_meta)
    logical_len = len(payload_stream)

    # Calculate physical length first: each page gives 1020 logical bytes -> 1024 physical bytes
    n_pages = math.ceil(logical_len / 1020)
    phys_xml_page = xml_logical_offset // 1020
    phys_xml_in_page = xml_logical_offset % 1020
    phys_xml_offset = phys_xml_page * 1024 + phys_xml_in_page
    phys_file_size = n_pages * 1024

    struct.pack_into(
        "<8sIIQQQQ",
        payload_stream,
        0,
        b"ASTM-E57",
        1,
        0,
        phys_file_size,
        phys_xml_offset,
        len(xml_meta),
        1024,
    )

    with out_path.open("wb") as fp:
        for pi in range(n_pages):
            chunk = bytes(payload_stream[pi * 1020 : (pi + 1) * 1020]).ljust(1020, b"\x00")
            crc = _crc32c(chunk)
            fp.write(chunk)
            fp.write(struct.pack("<I", crc))

    return {"path": str(out_path), "bytes": out_path.stat().st_size, "sha256": sha(out_path), **validate_e57(out_path)}


def validate_e57(path: Path) -> dict:
    raw = Path(path).read_bytes()
    if len(raw) < 1024 or len(raw) % 1024 != 0:
        raise ValueError("E57 file must consist of complete 1024-byte physical pages")
    n_pages = len(raw) // 1024
    logical = bytearray()
    for pi in range(n_pages):
        page = raw[pi * 1024 : (pi + 1) * 1024]
        chunk, crc_read = page[:1020], struct.unpack_from("<I", page, 1020)[0]
        if _crc32c(chunk) != crc_read:
            raise ValueError(f"E57 CRC32C mismatch on physical page {pi}")
        logical.extend(chunk)
    sig, maj, min_v, fsize, xml_phys_off, xml_len, pg_sz = struct.unpack_from("<8sIIQQQQ", logical, 0)
    if sig != b"ASTM-E57" or pg_sz != 1024 or fsize != len(raw):
        raise ValueError("Invalid E57 root header")
    xml_log_off = (xml_phys_off // 1024) * 1020 + (xml_phys_off % 1024)
    xml_txt = bytes(logical[xml_log_off : xml_log_off + xml_len]).decode("utf-8")
    m = re.search(r'recordCount="(\d+)"', xml_txt)
    if "<e57Root" not in xml_txt or m is None:
        raise ValueError("Malformed E57 XML root")
    return {"valid": True, "format": "e57", "version": f"{maj}.{min_v}", "points": int(m.group(1)), "pages": n_pages, "crc32c_verified": True}


def export_dxf_section(
    vertices: np.ndarray,
    faces: np.ndarray,
    out_path: Path,
    *,
    axis: str = "y",
    plane_coord_m: float = 1.0,
) -> dict:
    """Slice mesh triangles along a horizontal (y) or vertical (x/z) plane into a metric DXF section."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ax_idx = {"x": 0, "y": 1, "z": 2}.get(axis.lower())
    if ax_idx is None:
        raise ValueError("Section axis must be 'x', 'y', or 'z'")
    u_idx, v_idx = ((0, 2) if ax_idx == 1 else ((2, 1) if ax_idx == 0 else (0, 1)))

    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 6  # meters
    msp = doc.modelspace()
    segs = []
    tris = vertices[faces]
    for tri in tris:
        d = tri[:, ax_idx] - float(plane_coord_m)
        hits = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if (d[i] <= 0 < d[j]) or (d[j] <= 0 < d[i]):
                t = -d[i] / (d[j] - d[i])
                p = tri[i] + t * (tri[j] - tri[i])
                hits.append((float(p[u_idx]), float(p[v_idx])))
        if len(hits) >= 2:
            msp.add_line(hits[0], hits[1], dxfattribs={"layer": "SECTION"})
            segs.append((hits[0], hits[1]))
    doc.saveas(out_path)
    return {"path": str(out_path), "bytes": out_path.stat().st_size, "sha256": sha(out_path), **validate_dxf_section(out_path)}


def validate_dxf_section(path: Path) -> dict:
    doc = ezdxf.readfile(path)
    units = int(doc.header.get("$INSUNITS", 0))
    lines = sum(1 for e in doc.modelspace() if e.dxftype() in ("LINE", "LWPOLYLINE"))
    if units != 6:
        raise ValueError(f"Expected DXF $INSUNITS=6 (meters), got {units}")
    return {"valid": True, "format": "dxf_section", "units_code": units, "entities": int(lines)}


def export_experimental_ifc(vertices: np.ndarray, faces: np.ndarray, out_path: Path, provenance: dict) -> dict:
    """Experimental ISO-10303-21 IFC4 STEP geometry export (non-BIM certified; provenance embedded)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    pt_str = ",".join(f"({v[0]:.5f},{v[1]:.5f},{v[2]:.5f})" for v in vertices)
    tri_str = ",".join(f"({int(a)+1},{int(b)+1},{int(c)+1})" for a, b, c in faces)
    content = (
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('ViewDefinition [CoordinationView_V2.0]','ScanMerge3D Experimental IFC4 Export'),'2;1');\n"
        f"FILE_NAME('{out_path.name}','{ts}',('ScanMerge3D'),('Museum of Artistic Books'),'ScanMerge3D','','');\n"
        "FILE_SCHEMA(('IFC4'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        f"/* provenance: {json.dumps(provenance)} */\n"
        "#1=IFCPROJECT('0000000000000000000001',$,'ScanMerge3D Export',$,$,$,$,(#4),#2);\n"
        "#2=IFCUNITASSIGNMENT((#3));\n"
        "#3=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
        "#4=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#5,$);\n"
        "#5=IFCAXIS2PLACEMENT3D(#6,$,$);\n"
        "#6=IFCCARTESIANPOINT((0.,0.,0.));\n"
        f"#10=IFCCARTESIANPOINTLIST3D(({pt_str}));\n"
        f"#11=IFCTRIANGULATEDFACESET(#10,$,.T.,({tri_str}),$);\n"
        "#12=IFCSHAPEREPRESENTATION(#4,'Body','Tessellation',(#11));\n"
        "#13=IFCPRODUCTDEFINITIONSHAPE($,$,(#12));\n"
        "#14=IFCBUILDINGELEMENTPROXY('0000000000000000000014',$,'ReconstructedMesh',$,$,$,#13,$,.NOTDEFINED.);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )
    out_path.write_text(content, encoding="utf-8")
    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": sha(out_path),
        "experimental": True,
        "conformance_tested": False,
        **validate_ifc(out_path),
    }


def validate_ifc(path: Path) -> dict:
    txt = Path(path).read_text(encoding="utf-8")
    if not txt.startswith("ISO-10303-21;") or "END-ISO-10303-21;" not in txt:
        raise ValueError("Invalid STEP ISO-10303-21 envelope")
    for req in ("FILE_SCHEMA(('IFC4'))", "IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)", "IFCTRIANGULATEDFACESET", "IFCPROJECT"):
        if req not in txt:
            raise ValueError(f"Missing required IFC4 entity: {req}")
    return {"valid": True, "format": "ifc", "schema": "IFC4"}


def validate_ogc_tiles(tileset_dir: Path) -> dict:
    d = Path(tileset_dir)
    ts = json.loads((d / "tileset.json").read_text(encoding="utf-8"))
    if ts.get("asset", {}).get("version") != "1.1" or "root" not in ts:
        raise ValueError("Invalid OGC 3D Tiles 1.1 manifest")
    prov = json.loads((d / "scanmerge-provenance.json").read_text(encoding="utf-8"))
    leaf_uris: list[str] = []

    def _walk(node: dict):
        if "content" in node:
            leaf_uris.append(node["content"]["uri"])
        for ch in node.get("children", []):
            _walk(ch)

    _walk(ts["root"])
    for uri in leaf_uris:
        if not (d / uri).is_file():
            raise ValueError(f"Missing 3D Tiles leaf asset: {uri}")
    return {"valid": True, "format": "ogc_3dtiles", "version": "1.1", "leaves": len(leaf_uris), "coordinates": prov.get("coordinates")}


def export_usdz_or_report(glb_path: Path, out_usdz: Path) -> dict:
    """Validate zip USDZ if generated via macOS xcrun/RealityKit tools, reporting honestly if unavailable."""
    glb_path = Path(glb_path)
    out_usdz = Path(out_usdz)
    if sys.platform == "darwin":
        # Check if ScanMergeMetalTSDF swiftc/usdz helper exists; otherwise report honestly
        usdz_tool = shutil.which("usdzconvert")
        if usdz_tool:
            subprocess.run([usdz_tool, str(glb_path), str(out_usdz)], check=True, capture_output=True)
            with zipfile.ZipFile(out_usdz, "r") as zf:
                names = zf.namelist()
            return {"valid": True, "format": "usdz", "generated": True, "path": str(out_usdz), "entries": len(names)}
    return {
        "valid": False,
        "format": "usdz",
        "generated": False,
        "reason": "usdzconvert CLI unavailable on host; self-contained GLB archival mesh preserved.",
    }


def export_scene_bundle(
    scene_dir: Path,
    output_dir: Path,
    formats: list[str] | tuple[str, ...] = ("glb", "ply", "obj", "stl", "las", "e57", "dxf_section", "ifc"),
    *,
    section_axis: str = "y",
    section_coord_m: float = 0.0,
) -> dict:
    """Export validated archival/visualization derivatives cleanly without touching source scene."""
    scene_dir = Path(scene_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError("Choose a new output export directory")
    verts, faces, cols, prov = _collect_scene_geometry(scene_dir, level=0)

    archival_dir = output_dir / "archival"
    viz_dir = output_dir / "visualization"
    archival_dir.mkdir(parents=True)
    viz_dir.mkdir(parents=True)

    results: dict[str, dict] = {}
    glb_path = archival_dir / f"{scene_dir.name}.glb"
    write_glb(glb_path, verts, faces, [0.0, 0.0, 0.0], colors=cols)
    # Validate written GLB via independent reader read_glb
    rv, rf, _, _, _, _ = read_glb(glb_path)
    if len(rv) != len(verts) or len(rf) != len(faces):
        raise ValueError("GLB validation count mismatch")
    results["glb"] = {
        "valid": True, "format": "glb", "path": str(glb_path),
        "bytes": glb_path.stat().st_size, "sha256": sha(glb_path),
        "vertices": len(rv), "faces": len(rf),
    }

    for fmt in formats:
        f = fmt.lower().strip()
        if f == "glb":
            continue
        elif f == "ply":
            results["ply"] = export_ply(verts, faces, cols, archival_dir / f"{scene_dir.name}.ply", prov)
        elif f == "obj":
            results["obj"] = export_obj(verts, faces, archival_dir / f"{scene_dir.name}.obj", prov)
        elif f == "stl":
            results["stl"] = export_stl(verts, faces, archival_dir / f"{scene_dir.name}.stl", prov)
        elif f in ("las", "laz"):
            results[f] = export_las_or_laz(verts, cols, archival_dir / f"{scene_dir.name}.{f}", prov, compress_laz=(f == "laz"))
        elif f == "e57":
            results["e57"] = export_e57(verts, archival_dir / f"{scene_dir.name}.e57", prov)
        elif f == "ogc_3dtiles":
            ogc_out = viz_dir / "3dtiles"
            export_ogc_tiles(scene_dir, ogc_out)
            results["ogc_3dtiles"] = {"path": str(ogc_out), **validate_ogc_tiles(ogc_out)}
        elif f == "dxf_section":
            results["dxf_section"] = export_dxf_section(
                verts, faces, archival_dir / f"{scene_dir.name}-section.dxf",
                axis=section_axis, plane_coord_m=section_coord_m,
            )
        elif f == "ifc":
            results["ifc"] = export_experimental_ifc(verts, faces, archival_dir / f"{scene_dir.name}.ifc", prov)
        elif f == "usdz":
            results["usdz"] = export_usdz_or_report(glb_path, viz_dir / f"{scene_dir.name}.usdz")
        else:
            raise ValueError(f"Unsupported export format: {fmt!r}")

    manifest = {
        "schema_version": 1,
        "provenance": prov,
        "separation": {"archival": str(archival_dir), "visualization": str(viz_dir)},
        "exports": results,
    }
    atomic_json(output_dir / "export-manifest.json", manifest)
    return manifest
