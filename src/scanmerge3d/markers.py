"""Generate real AprilTag 36h11 labels with metric print geometry."""
from pathlib import Path
import json
import cv2
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.lib.pagesizes import A4


FAMILY = 'tag36h11'


def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def marker_cells(tag_id):
    d = dictionary()
    if type(tag_id) is not int or not 0 <= tag_id < len(d.bytesList):
        raise ValueError('Tag ID outside tag36h11 dictionary')
    cells = cv2.aruco.generateImageMarker(d, tag_id, d.markerSize + 2, borderBits=1)
    return cells == 0


def write_sheet(path, ids, size_mm=50.0):
    """size_mm is the outer black-border width, not the sticker width."""
    ids = list(ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Supply unique marker IDs')
    if not np.isfinite(size_mm) or not 20 <= size_mm <= 250:
        raise ValueError('Marker size must be 20-250 mm')
    markers = [(i, marker_cells(i)) for i in ids]
    quiet = size_mm / 8
    pitch_x, pitch_y = size_mm + 2*quiet + 6, size_mm + 2*quiet + 13
    cols, rows = int(190 // pitch_x), int(257 // pitch_y)
    if not cols or not rows:
        raise ValueError('Marker does not fit A4 with quiet zone; use a larger sheet')
    path = Path(path)
    if path.suffix.lower() != '.pdf':
        raise ValueError('Output must be a PDF path')
    registry = path.with_suffix('.json')
    if path.exists() or registry.exists():
        raise FileExistsError('Refusing to overwrite an existing sheet or registry')
    c = canvas.Canvas(str(path), pagesize=A4)
    per_page = cols * rows
    for index, (tag_id, cells) in enumerate(markers):
        j = index % per_page
        if j == 0:
            c.setFont('Helvetica', 9)
            c.drawString(10*mm, 286*mm, 'ScanMerge3D | Print at 100% / Actual size')
            c.line(10*mm, 13*mm, 110*mm, 13*mm)
            for i in range(0, 101, 10):
                c.line((10+i)*mm, 11*mm, (10+i)*mm, 15*mm)
            c.drawString(10*mm, 7*mm, '100 mm calibration line - verify with ruler')
        x = 10 + (j % cols)*pitch_x + quiet
        y = 277 - (j // cols)*pitch_y - quiet - size_mm
        cell = size_mm / len(cells)
        c.setFillColorRGB(1, 1, 1)
        c.rect((x-quiet)*mm, (y-quiet)*mm, (size_mm+2*quiet)*mm, (size_mm+2*quiet)*mm, fill=1, stroke=0)
        c.setFillColorRGB(0, 0, 0)
        for row, col in np.argwhere(cells):
            c.rect((x+col*cell)*mm, (y+(len(cells)-1-row)*cell)*mm, cell*mm, cell*mm, fill=1, stroke=0)
        c.setFont('Helvetica', 9)
        c.drawString(x*mm, (y-quiet-4)*mm, f'{FAMILY}:{tag_id:03d} | {size_mm:g} mm')
        if j == per_page-1 or index == len(markers)-1:
            c.showPage()
    c.save()
    registry.write_text(json.dumps({'family': FAMILY, 'units': 'm', 'markers': [
        {'tag_id': i, 'nominal_size_m': size_mm/1000, 'measured_size_m': None} for i in ids]}, indent=2)+'\n')
    return registry
