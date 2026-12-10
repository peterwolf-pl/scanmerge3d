import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient

from scanmerge3d.capture_import import CaptureImportManager, inspect_capture_package
from scanmerge3d.studio import create_app
from scanmerge3d.transfer import create_app as create_transfer_app
from test_tiles import fixture


def test_resumable_partial_chunk_upload_and_status(tmp_path):
    ident = str(uuid4())
    rgb_bytes = b"synthetic-rgb-payload-" * 20
    manifest_bytes = json.dumps({
        "schema_version": 1, "session_id": ident, "state": "complete", "frame_count": 1,
    }).encode()
    files = {
        "manifest.json": manifest_bytes,
        "frame_00000000/frame.json": b"{}",
        "frame_00000000/rgb.jpg": rgb_bytes,
    }
    offer = {
        "session_id": ident,
        "files": [{"path": n, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()} for n, b in files.items()],
    }
    headers = {"authorization": "Bearer " + "z" * 32}

    with TestClient(create_transfer_app(tmp_path, "z" * 32)) as c:
        r0 = c.post("/v1/offer", json=offer, headers=headers)
        assert r0.status_code == 200 and len(r0.json()["missing"]) == 3

        split = len(rgb_bytes) // 2
        part_hdrs = {**headers, "x-scanmerge-allow-partial": "1"}
        rp1 = c.put(f"/v1/session/{ident}/file/frame_00000000/rgb.jpg", content=rgb_bytes[:split], headers=part_hdrs)
        assert rp1.status_code == 200
        assert rp1.json()["verified"] is False
        assert rp1.json()["partial_bytes"] == split

        # Re-offer reports partial byte offset for interrupted file
        r_re = c.post("/v1/offer", json=offer, headers=headers).json()
        assert r_re["partial"]["frame_00000000/rgb.jpg"] == split

        # Resume remaining bytes with X-ScanMerge-Offset
        res_hdrs = {**headers, "x-scanmerge-offset": str(split)}
        rp2 = c.put(f"/v1/session/{ident}/file/frame_00000000/rgb.jpg", content=rgb_bytes[split:], headers=res_hdrs)
        assert rp2.status_code == 200
        assert rp2.json()["verified"] is True
        assert rp2.json()["resumed_from"] == split

        # Upload remaining small files & inspect live /v1/status before publish
        for n in ("manifest.json", "frame_00000000/frame.json"):
            assert c.put(f"/v1/session/{ident}/file/{n}", content=files[n], headers=headers).status_code == 200
        st = c.get("/v1/status", headers=headers).json()
        assert len(st["pending_staging"]) == 1
        assert st["pending_staging"][0]["verified_bytes"] == sum(len(v) for v in files.values())

        assert c.post(f"/v1/session/{ident}/publish", headers=headers).json()["published"] is True
        assert (tmp_path / "captures" / f"{ident}.scanmerge" / "frame_00000000" / "rgb.jpg").read_bytes() == rgb_bytes


def test_batch_duplicate_incomplete_and_watched_import(tmp_path):
    ws = tmp_path / "ws"
    drop_dir = tmp_path / "drop_inbox"
    drop_dir.mkdir(parents=True)

    good_cap = drop_dir / "valid_room.scanmerge"
    fixture(good_cap)
    for fdir in good_cap.glob("frame_*"):
        (fdir / "rgb.jpg").write_bytes(b"synthetic-jpg-bytes")
    mg = json.loads((good_cap / "manifest.json").read_text())
    mg["session_id"] = str(uuid4())
    (good_cap / "manifest.json").write_text(json.dumps(mg))

    inc_cap = drop_dir / "incomplete_room.scanmerge"
    inc_cap.mkdir()
    (inc_cap / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "session_id": str(uuid4()), "state": "recording", "frame_count": 0,
    }))

    mgr = CaptureImportManager(ws)
    res1 = mgr.batch_import([good_cap, inc_cap])
    assert len(res1["imported"]) == 1
    assert len(res1["incomplete"]) == 1
    assert len(res1["duplicates"]) == 0

    # Re-importing same capture is rejected as duplicate without overwriting
    res2 = mgr.batch_import([good_cap])
    assert len(res2["imported"]) == 0
    assert len(res2["duplicates"]) == 1

    # Configure watched directory via Studio API & scan
    client = TestClient(create_app(ws))
    headers = {"Origin": "http://127.0.0.1:8765"}

    cap2 = drop_dir / "watched_second.scanmerge"
    fixture(cap2)
    for fdir in cap2.glob("frame_*"):
        (fdir / "rgb.jpg").write_bytes(b"synthetic-jpg-bytes")
    m2 = json.loads((cap2 / "manifest.json").read_text())
    m2["session_id"] = str(uuid4())
    (cap2 / "manifest.json").write_text(json.dumps(m2))

    assert client.post("/api/imports/watched", headers=headers, json={"watched_dirs": [str(drop_dir)]}).status_code == 200
    scan_res = client.post("/api/imports/scan", headers=headers).json()
    assert len(scan_res["imported"]) == 1
    assert scan_res["imported"][0]["imported_as"] == "watched_second.scanmerge"
    assert len(scan_res["duplicates"]) == 1
    assert len(scan_res["incomplete"]) == 1
