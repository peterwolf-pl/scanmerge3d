"""Local (not HTTP) import of an entire iOS ObjectSets take into a Studio workspace."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import plistlib
import re
import stat
import tempfile
from pathlib import Path
from uuid import UUID

from PIL import Image

EXTENSIONS = {'.jpg', '.jpeg', '.heic', '.heif', '.png', '.tiff', '.tif'}
MIN_IMAGES = 20  # apps/macos-objectcapture worker contract
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def directory(p):
    if p.is_symlink() or not p.is_dir():
        raise ValueError(f'Expected a directory, not a link: {p.name}')
    return p


def uuid_name(s):
    if not isinstance(s, str) or str(UUID(s)) != s:
        raise ValueError('Expected canonical take UUID')
    return s


def read_json(p):
    if p.is_symlink() or not p.is_file() or p.stat().st_size > 1024 * 1024:
        raise ValueError(f'Missing or invalid {p.name}')
    record = json.loads(p.read_bytes())
    if not isinstance(record, dict):
        raise ValueError(f'Invalid {p.name}')
    return record


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def copy_tree(fd, target, rel, hashes):
    """Walk pinned source directories, never follow links, detect mid-copy changes."""
    before = os.fstat(fd)
    target.mkdir()
    for name in os.listdir(fd):
        dest = target / name
        mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
        if stat.S_ISDIR(mode):
            child = os.open(name, DIR_FLAGS, dir_fd=fd)
            try:
                copy_tree(child, dest, rel / name, hashes)
            finally:
                os.close(child)
        elif stat.S_ISREG(mode):
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(name, flags, dir_fd=fd), 'rb') as src, dest.open('xb') as out:
                info = os.fstat(src.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError('Source file changed type')
                h = hashlib.sha256()
                while chunk := src.read(1024 * 1024):
                    h.update(chunk)
                    out.write(chunk)
                if os.fstat(src.fileno()).st_ctime_ns != info.st_ctime_ns or out.tell() != info.st_size:
                    raise ValueError(f'Source changed: {name}')
            if digest(dest) != h.hexdigest():
                raise ValueError(f'Copy verification failed: {name}')
            hashes[str(rel / name)] = h.hexdigest()
        else:
            raise ValueError(f'Links and special files cannot be imported: {name}')
    if os.fstat(fd).st_ctime_ns != before.st_ctime_ns:
        raise ValueError('Source directory changed during import')


def summarize(source):
    take = read_json(source / 'take.json')
    uid = uuid_name(take.get('session_id'))
    label, state = take.get('object_label'), take.get('state')
    declared = take.get('photo_count')
    if not isinstance(label, str) or not label.strip() or state not in ('recording', 'partial', 'finished') or type(declared) is not int or declared < 0:
        raise ValueError('Invalid take label, state or photo_count')
    images = directory(directory(source / 'photos') / uid)
    metadata = directory(source / 'metadata')
    count = 0
    for img in images.iterdir():
        if img.is_symlink() or not img.is_file():
            raise ValueError(f'Unexpected image entry: {img.name}')
        if img.name.startswith('.'):
            continue
        if not re.fullmatch(r'photo_[0-9]{8}\.jpg', img.name):
            raise ValueError(f'Unexpected image entry: {img.name}')
        side = directory(metadata / img.stem)
        rec = read_json(side / 'photo.json')
        if rec.get('file') != str(img.relative_to(source)):
            raise ValueError(f'Incorrect image reference: {img.name}')
        def finite(n):
            return type(n) in (float, int) and math.isfinite(n)

        for key, n in [('intrinsics', 3), ('T_arkit_camera', 4)]:
            rows = rec.get(key)
            if not isinstance(rows, list) or len(rows) != n or not all(isinstance(row, list) and len(row) == n and all(finite(v) for v in row) for row in rows):
                raise ValueError(f'Invalid {key} for {img.name}')
        if (not finite(rec.get('timestamp_s')) or rec.get('acquisition') not in ('arkit_high_resolution_frame', 'arkit_video_frame')
                or not all(type(rec.get(k)) is int and rec[k] > 0 for k in ('rgb_width', 'rgb_height'))):
            raise ValueError(f'Invalid camera metadata for {img.name}')
        with Image.open(img) as jpeg:
            if jpeg.format != 'JPEG' or jpeg.size != (rec['rgb_width'], rec['rgb_height']):
                raise ValueError(f'JPEG dimensions do not match {img.name}')
        with img.open('rb') as f:
            if f.read(2) != b'\xff\xd8' or img.stat().st_size < 4:
                raise ValueError(f'Invalid JPEG: {img.name}')
            f.seek(-2, os.SEEK_END)
            if f.read() != b'\xff\xd9':
                raise ValueError(f'Incomplete JPEG: {img.name}')
        exif = side / 'exif.plist'
        if not exif.is_file() or exif.is_symlink() or not exif.stat().st_size:
            raise ValueError(f'Missing EXIF for {img.name}')
        try:
            if exif.stat().st_size > 1024 * 1024 or not isinstance(plistlib.loads(exif.read_bytes()), dict):
                raise ValueError('Expected EXIF dictionary')
        except (ValueError, plistlib.InvalidFileException, OverflowError) as exc:
            raise ValueError(f'Invalid EXIF for {img.name}') from exc
        for field, name, stride in [('depth', 'depth.f32le', 4), ('confidence', 'confidence.u8', 1)]:
            raster = rec.get(field)
            if raster is None:
                continue
            if not isinstance(raster, dict) or raster.get('file') != name or raster.get('bytes_per_pixel') != stride or not all(type(raster.get(k)) is int and raster[k] > 0 for k in ('width', 'height')):
                raise ValueError(f'Invalid {field} descriptor for {img.name}')
            p = side / name
            if p.is_symlink() or not p.is_file() or p.stat().st_size != raster['width'] * raster['height'] * stride:
                raise ValueError(f'Invalid {field} file for {img.name}')
        count += 1
    if state == 'finished' and declared != count:
        raise ValueError('Finished take photo_count does not match the committed JPEGs')
    return dict(folder=uid, kind='take', label=label, state=state, count=count)


def import_take(source, workspace):
    source, workspace = Path(source).absolute(), Path(workspace).absolute()
    for p in (workspace, source):
        if p.resolve() != p:
            raise ValueError('Choose a directory without symlink components')
        directory(p)
    store = workspace / 'object-takes'
    if store.is_relative_to(source) or source.is_relative_to(store):
        raise ValueError('Choose an exported take outside the archive')
    read_json(source / 'take.json')  # reject selecting ObjectSets / a whole disk before copying
    store.mkdir(exist_ok=True)
    directory(store)
    with tempfile.TemporaryDirectory(prefix='.import-', dir=store) as tmp:
        staged = Path(tmp) / 'entry'
        staged.mkdir()
        hashes = {}
        fd = os.open(source, DIR_FLAGS)
        try:
            copy_tree(fd, staged / 'source', Path(), hashes)
        finally:
            os.close(fd)
        summary = summarize(staged / 'source')
        (staged / 'summary.json').write_text(json.dumps(summary))
        (staged / 'sha256.json').write_text(json.dumps(hashes, sort_keys=True))
        dest = store / summary['folder']
        fd = os.open(store, DIR_FLAGS)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if os.path.lexists(dest):
                raise ValueError(f'Take {dest.name} is already archived; nothing replaced')
            staged.rename(dest)
        finally:
            os.close(fd)
        return summary


def legacy_images(folder):
    entries = list(directory(folder).iterdir())
    for p in folder.rglob('*'):
        if p.is_symlink() or not (p.is_dir() or p.is_file()):
            raise ValueError('Photo input contains a link or special file')
    return sum(p.is_file() and not p.name.startswith('.') and p.suffix.lower() in EXTENSIONS for p in entries)


def catalog(root):
    inputs, warnings = [], []
    store = root / 'object-takes'
    if store.is_symlink():
        raise ValueError('Object archive must not be a link')
    for p in sorted(store.iterdir()) if store.exists() else []:
        if p.name.startswith('.'):
            continue
        try:
            uuid_name(p.name)
            summary = read_json(directory(p) / 'summary.json')
            if (summary.get('folder') != p.name or summary.get('kind') != 'take'
                    or not isinstance(summary.get('label'), str) or not isinstance(summary.get('state'), str)
                    or type(summary.get('count')) is not int):
                raise ValueError('Invalid take summary')
            inputs.append(summary)
        except (ValueError, OSError) as exc:
            warnings.append(f'{p.name}: {exc}')
    photos = root / 'photos'
    if photos.is_symlink():
        raise ValueError('Photos folder must not be a link')
    for p in sorted(directory(photos).iterdir()) if photos.exists() else []:
        if p.name.startswith('.') or not p.is_dir():
            continue
        try:
            inputs.append(dict(kind='legacy', folder=p.name, label=p.name, state='photo folder',
                               count=legacy_images(p)))
        except (ValueError, OSError) as exc:
            warnings.append(f'{p.name}: {exc}')
    return inputs, warnings


def take_input(workspace, uid, verify=False):
    entry = directory(directory(workspace / 'object-takes') / uuid_name(uid))
    source = directory(entry / 'source')
    if verify:
        receipt = entry / 'sha256.json'
        if receipt.is_symlink() or not receipt.is_file():
            raise ValueError('Missing archive checksum receipt')
        hashes = json.loads(receipt.read_bytes())
        if not isinstance(hashes, dict):
            raise ValueError('Invalid archive checksum receipt')
        for p in source.rglob('*'):
            if p.is_symlink() or not (p.is_dir() or p.is_file()):
                raise ValueError(f'Unexpected archive entry: {p.name}')
            if p.is_file() and hashes.pop(str(p.relative_to(source)), None) != digest(p):
                raise ValueError(f'Archive checksum mismatch: {p.name}')
        if hashes:
            raise ValueError('Missing archived file: ' + next(iter(hashes)))
    summary = summarize(source)
    if summary['folder'] != uid:
        raise ValueError('Archive identity mismatch')
    return directory(directory(source / 'photos') / uid), summary['count']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('workspace', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(import_take(args.source, args.workspace)))
    except (OSError, ValueError) as e:
        parser.exit(1, f'{e}\n')
