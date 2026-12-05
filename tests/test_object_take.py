"""Synthetic byte fixtures only. No camera data or real reconstruction."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import plistlib

from PIL import Image
import time
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from scanmerge3d.object_take import import_take
from scanmerge3d.studio import create_app


def fixture(root, count=2):
    uid = str(uuid4())
    take = root / 'renamed exported take'
    images = take / 'photos' / uid
    images.mkdir(parents=True)
    (take / 'take.json').write_text(json.dumps(dict(session_id=uid, object_label='Synthetic press',
                                                    photo_count=count, state='finished')))
    for i in range(count):
        name = f'photo_{i:08d}'
        meta = take / 'metadata' / name
        meta.mkdir(parents=True)
        (meta / 'photo.json').write_text(json.dumps(dict(file=f'photos/{uid}/{name}.jpg',
            rgb_width=1, rgb_height=1, timestamp_s=float(i), acquisition='arkit_video_frame',
            intrinsics=[[1,0,0],[0,1,0],[0,0,1]], T_arkit_camera=[[int(a == b) for a in range(4)] for b in range(4)],
            depth=dict(file='depth.f32le', width=1, height=2, bytes_per_pixel=4))))
        (meta / 'depth.f32le').write_bytes(bytes(8))
        (meta / 'exif.plist').write_bytes(plistlib.dumps({'Synthetic': True}, fmt=plistlib.FMT_BINARY))
        Image.new('RGB', (1, 1)).save(images / (name + '.jpg'))
    return take, uid


def tree(p):
    return {str(f.relative_to(p)): hashlib.sha256(f.read_bytes()).hexdigest() for f in p.rglob('*') if f.is_file()}


def test_concurrent_archival_and_orphan(tmp_path):
    take, uid = fixture(tmp_path)
    (take / 'metadata' / 'unused').mkdir()
    (take / 'metadata' / 'unused' / 'unknown.sidecar').write_bytes(b'orphan')
    workspace = tmp_path / 'work'; workspace.mkdir()
    before = tree(take)
    def run():
        try:
            return import_take(take, workspace)['count']
        except ValueError as exc:
            assert 'already archived' in str(exc)
            return 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(f.result() for f in [pool.submit(run), pool.submit(run)]) == [0, 2]
    archive = workspace / 'object-takes' / uid
    assert tree(take) == tree(archive / 'source') == before == json.loads((archive / 'sha256.json').read_text())
    assert list(archive.parent.iterdir()) == [archive]


@pytest.mark.parametrize('bad', ['raster', 'unsafe-reference', 'link', 'image', 'count', 'missing-exif', 'uuid', 'linked-store'])
def test_bad_take_does_not_publish(tmp_path, bad):
    take, uid = fixture(tmp_path)
    workspace = tmp_path / 'work'; workspace.mkdir()
    meta = take / 'metadata' / 'photo_00000000'
    if bad == 'raster': (meta / 'depth.f32le').write_bytes(b'')
    if bad == 'unsafe-reference': (meta / 'photo.json').write_text('{"file":"../other"}')
    if bad == 'link': (take / '.hidden-link').symlink_to(tmp_path)
    if bad == 'image': next((take / 'photos' / uid).iterdir()).write_bytes(b'broken')
    if bad == 'missing-exif': (meta / 'exif.plist').unlink()
    if bad in ('count', 'uuid'):
        p = take / 'take.json'; d = json.loads(p.read_bytes())
        d.update({'photo_count':4} if bad == 'count' else {'session_id':'../other'})
        p.write_text(json.dumps(d))
    if bad == 'linked-store': (workspace / 'object-takes').symlink_to(take, target_is_directory=True)
    with pytest.raises((ValueError, OSError)):
        import_take(take, workspace)
    assert not (workspace / 'object-takes' / uid).exists()
    assert not list(workspace.glob('object-takes/.import-*'))


def test_native_input_job_lifecycle(tmp_path):
    take, uid = fixture(tmp_path, 20)
    workspace = tmp_path / 'work'; workspace.mkdir()
    worker = tmp_path / 'synthetic-worker'
    worker.write_text("#!/bin/sh\nset -eu\n[ -f \"$1/photo_00000019.jpg\" ]\n"
                      "if [ \"$3\" = raw ]; then echo '{\"event\":\"error\",\"message\":\"synthetic failure\"}'; exit 2; fi\n"
                      "printf fixture > \"$2\"\necho '{\"event\":\"finished\"}'\n")
    worker.chmod(0o700)
    imported = import_take(take, workspace)
    headers = {'origin':'http://127.0.0.1:8765'}
    with TestClient(create_app(workspace, worker)) as c:
        def submit(**overrides):
            return c.post('/api/photos/reconstruct', headers=headers, json=dict(
                {'kind':'take', 'folder':uid, 'detail':'preview', 'workspace':str(workspace)}, **overrides))
        (workspace / 'photos' / uid).mkdir()  # legacy and archived take with same name
        data = c.get('/api/object-inputs').json()
        assert data['minimum'] == 20 and data['worker_configured'] and data['workspace'] == str(workspace)
        assert imported in data['inputs'] and len(data['inputs']) == 2
        for args in ({'folder':'../photos'}, {'workspace':'/wrong'}, {'kind':'legacy'}):
            assert submit(**args).status_code == 400
        for quality, expected in [('preview', 'complete'), ('raw', 'failed')]:
            job = submit(detail=quality).json()['id']
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                status = c.get('/api/jobs/' + job).json()
                if status['state'] in ('complete', 'failed'): break
                time.sleep(.02)
            assert status['state'] == expected
            if expected == 'complete':
                assert Path(status['model_path']) == workspace / 'results' / job / 'model.usdz'
                assert c.get(f'/api/jobs/{job}/files/model.usdz').content == b'fixture'
            else:
                assert status['worker_error'] == 'synthetic failure' and 'model.usdz' not in status['files']
        source = workspace / 'object-takes' / uid / 'source'
        (source / 'metadata/photo_00000000/depth.f32le').write_bytes(b'X' * 8)
        from scanmerge3d.object_take import take_input
        with pytest.raises(ValueError, match='Archive checksum mismatch: depth.f32le'):
            take_input(workspace, uid, verify=True)
