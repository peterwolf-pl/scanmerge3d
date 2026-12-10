"""Sequential, resumable TSDF tiles on one metric lattice."""
from collections import OrderedDict
import argparse
import fcntl
import hashlib
import itertools
import json
import math
import os
import shutil
from pathlib import Path
from uuid import uuid4
import numpy as np
import cv2
from .calibration import load_calibration, has_distortion, has_rgb_depth_offset, depth_intrinsics, undistort_image
from .capture import projection
from .fusion import Volume, NoSurface, write_mesh
from .fusion_metal import (
    MetalBudgetError,
    MetalError,
    MetalSettings,
    MetalTSDFClient,
    find_metal_worker,
    metal_capability,
)
from .layout import FRAME, frame_directories
from .pointcloud import _raster
from .refinement_gate import metric_pose, validate_saved_network
from .sparse_tsdf import SparseVolume
from .spatial_index import index_frames_to_aabbs
from .submap_ba import interpolate_submap_correction
from .tile_integrity import (
    FINGERPRINT_VERSION,
    check_boundary_consistency,
    compute_reconstruction_fingerprint,
    validate_tile_ownership,
    weld_tile_seams,
)


def plan_tiles(bounds, voxel, cells=96, halo=4):
    b=np.asarray(bounds,float)
    if b.shape!=(6,) or not np.isfinite(b).all() or np.any(b[3:]<=b[:3]):
        raise ValueError('Invalid ROI bounds')
    if not .003<=voxel<=.2 or not 8<=cells<=180 or not 4<=halo<=16:
        raise ValueError('Invalid voxel, tile or halo setting')
    ratio=(b[3:]-b[:3])/voxel
    nearest=np.rint(ratio)
    ratio=np.where(np.abs(ratio-nearest)<=1e-9,nearest,ratio)
    shape=tuple(max(1,math.ceil(float(x))) for x in ratio)
    counts=tuple(math.ceil(n/cells) for n in shape)
    if math.prod(counts)>10000 or (cells+2*halo+1)**3>8_000_000:
        raise ValueError('Tile count or per-tile voxel budget exceeded')
    tiles=[]
    for i in itertools.product(*(range(n) for n in counts)):
        lo=np.array(i)*cells; hi=np.minimum(lo+cells,shape)
        tiles.append({'id':'tile-'+'-'.join(map(str,i)), 'lo':lo.tolist(),'hi':hi.tolist(),
                      'halo_lo':np.maximum(0,lo-halo).tolist(),
                      'halo_hi':np.minimum(shape,hi+halo).tolist()})
    return b[:3],np.array(shape),tiles


def select_faces(vertices,faces,lo,hi,shape):
    """Half-open core ownership in global lattice coordinates; last edge closed."""
    lo,hi,shape=map(np.asarray,(lo,hi,shape))
    center=vertices[faces].mean(axis=1)
    snap=np.rint(center)
    center=np.where(np.abs(center-snap)<1e-5,snap,center)
    keep=np.all((center>=lo)&((center<hi)|((hi==shape)&(center<=hi))),axis=1)
    faces=faces[keep]
    used,indices=np.unique(faces.ravel(),return_inverse=True)
    return vertices[used],indices.reshape(-1,3)


def visible(P, width, height, lower, upper, trunc):
    """Conservative AABB/frustum test; false positives are safe."""
    pts=np.array(list(itertools.product(*zip(lower,upper))))
    q=pts@P[:,:3].T+P[:,3]; x,y,z=q.T
    planes=(z-.15,5+trunc-z,x+.5*z,(width-.5)*z-x,
            y+.5*z,(height-.5)*z-y)
    return not any(np.max(p)<-1e-7 for p in planes)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    temp=path.with_name('.'+path.name+'-'+uuid4().hex)
    try:
        temp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
        os.replace(temp,path)
    finally: temp.unlink(missing_ok=True)


def _submap_matrix(entries, segment, frame_index, interpolate=False):
    if not entries:
        return None
    if interpolate:
        return interpolate_submap_correction(entries, segment, frame_index)
    for entry in entries:
        seg = entry.get('segment', '')
        if (not seg or seg == segment) and int(entry['index_lo']) <= frame_index <= int(entry['index_hi']):
            M = np.asarray(entry['M'], float)
            projection(np.eye(3), M)
            return None if np.allclose(M, np.eye(4), atol=1e-9) else M
    return None

def index_frames(captures,network,frame_step):
    if frame_step<1 or not captures or len({p.name for p in captures})!=len(captures):
        raise ValueError('Invalid or duplicate captures')
    if len(captures)>1 and network is None:
        raise ValueError('Multiple captures require a successful network')
    transforms={} if network is None else network['T_reference_session']
    if network is not None:
        if network.get('ready_for_export') is not True or network.get('units', 'm') != 'm' or network.get('disconnected'):
            raise ValueError('Network is not approved for export')
        if network.get('optimizer_converged') is False or any(e.get('consistent') is False for e in network.get('edges', [])):
            raise ValueError('Rejected rigid network optimization')
        for T in transforms.values():
            metric_pose(T)
        if 'reference' in network and not np.allclose(metric_pose(transforms[network['reference']]), np.eye(4), atol=1e-7, rtol=0):
            raise ValueError('Invalid reference gauge')
        if 'submap_acceptance' in network or 'submap_validation' in network:
            validate_saved_network(network)
        if any(p.name not in transforms for p in captures):
            raise ValueError('Network is not approved or missing a session')
    submap_map={} if network is None else network.get('submap_corrections',{})
    frames=[]; sources=[]
    for root in captures:
        manifest_path=root/'manifest.json'; manifest=json.loads(manifest_path.read_text())
        if manifest.get('state')!='complete': raise ValueError('Only complete captures can be tiled')
        A=np.asarray(transforms.get(root.name,np.eye(4)),float)
        projection(np.eye(3),A)
        cal=load_calibration(root)
        use_dist=has_distortion(cal)
        T_rd=np.asarray(cal['T_rgb_depth'],float) if has_rgb_depth_offset(cal) else None
        raw_submaps=submap_map.get(root.name) or []
        non_id_submaps=[e for e in raw_submaps if not np.allclose(np.asarray(e['M'],float),np.eye(4),atol=1e-9)]
        h=hashlib.sha256(); h.update(sha(manifest_path).encode())
        if cal is not None:
            h.update(json.dumps(cal,sort_keys=True).encode())
        for folder in frame_directories(root,manifest)[::frame_step]:
            meta_path=folder/'frame.json'; m=json.loads(meta_path.read_text())
            h.update(folder.relative_to(root).as_posix().encode());h.update(sha(meta_path).encode())
            if not m.get('depth') or not m.get('confidence'): continue
            seg=folder.parent.name if manifest.get('schema_version')==2 else ''
            f_idx=int(m['index']) if 'index' in m else int(FRAME.fullmatch(folder.name)[1])
            M_sm=_submap_matrix(raw_submaps,seg,f_idx,interpolate=bool(network and network.get('interpolate_submaps')))
            T_base=A@np.asarray(m['T_arkit_camera'],float)
            T=T_base if M_sm is None else M_sm@T_base
            K=np.asarray(m['intrinsics'],float)
            P=projection(K,T); w,hh=int(m['rgb_width']),int(m['rgb_height'])
            if min(w,hh)<=0: raise ValueError('Invalid image dimensions')
            if use_dist:
                m['_distortion']=cal['distortion']
            if T_rd is not None:
                m['_T_depth']=T@T_rd
                m['_P_depth']=projection(K,m['_T_depth'])
            snapshots=[]
            for name in ('depth.f32le','confidence.u8'):
                p=folder/name; before=p.stat(); h.update(sha(p).encode());after=p.stat()
                if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                    raise ValueError('Source changed during indexing')
                snapshots.append((after.st_size,after.st_mtime_ns))
            frames.append((folder,m,K,T,P,w,hh,snapshots))
            if len(frames)>100000: raise ValueError('Frame index exceeds prototype budget')
        rec={'name':root.name,'session_id':manifest['session_id'],'sha256':h.hexdigest(),'transform':A.tolist()}
        if non_id_submaps:
            rec['submap_corrections']=non_id_submaps
        sources.append(rec)
    if not frames: raise ValueError('No eligible depth frames')
    return frames,sources


_DISTORT_MAPS={}

def _load_rasters(folder, m, snapshots, cache=None, max_cached=128):
    for name, expected in zip(('depth.f32le', 'confidence.u8'), snapshots):
        st = (folder / name).stat()
        if (st.st_size, st.st_mtime_ns) != expected:
            raise ValueError('Capture changed during processing')
    if cache is not None and folder in cache:
        cache.move_to_end(folder)
        return cache[folder]
    d = _raster(folder, m['depth'], '<f4', 'depth.f32le')
    c = _raster(folder, m['confidence'], 'u1', 'confidence.u8')
    dist = m.get('_distortion')
    if dist is not None:
        Kd = depth_intrinsics(m['intrinsics'], (int(m['rgb_width']), int(m['rgb_height'])), (d.shape[1], d.shape[0]))
        d = undistort_image(d, Kd, dist, _DISTORT_MAPS, cv2.INTER_NEAREST)
        c = undistort_image(c, Kd, dist, _DISTORT_MAPS, cv2.INTER_NEAREST)
    if cache is not None:
        cache[folder] = (d, c)
        if len(cache) > max_cached:
            cache.popitem(last=False)
    return d, c


def _open_metal_backend(backend, metal_settings=None):
    b = 'cpu' if backend == 'dense' else backend
    if b not in ('auto', 'metal', 'cpu', 'sparse'):
        raise ValueError("Invalid TSDF backend; expected 'auto', 'metal', 'cpu', or 'sparse'")
    if b in ('cpu', 'sparse'):
        return None
    if b == 'metal':
        if find_metal_worker() is None:
            raise RuntimeError('Metal TSDF binary not found; run apps/macos-tsdf/build.sh')
        return MetalTSDFClient(settings=metal_settings)
    return MetalTSDFClient(settings=metal_settings) if metal_capability().get('available') else None


class _MetalSessionManager:
    """Own a MetalTSDFClient across tiles with safe restart and telemetry aggregation."""

    def __init__(self, backend, metal_settings=None):
        self.backend = backend
        self.settings = metal_settings or MetalSettings()
        self.client = None
        self.frame_ids = {}
        self.restarts = 0
        self.fallbacks = []
        self._totals = {k: 0 for k in ('hits', 'misses', 'evictions', 'registrations', 'batches')}
        self._peaks = {k: 0 for k in (
            'peak_frames', 'peak_frame_bytes', 'peak_workspace_bytes',
            'peak_resource_bytes', 'peak_device_allocated_bytes',
        )}
        self._last_info = {}

    def __enter__(self):
        self.client = _open_metal_backend(self.backend, self.settings)
        if self.client is not None:
            self.client.__enter__()
            self._capture_info(self.client)
        return self

    def __exit__(self, *_exc):
        self.disable()

    def _capture_info(self, client):
        t = client.telemetry()
        self._last_info = {
            'protocol': t['protocol'],
            'device': t['device'],
            'pressure': t['pressure'],
            'effective_budget_bytes': t['effective_budget_bytes'],
            'recommended_working_set': t['recommended_working_set'],
            'physical_memory': t['physical_memory'],
        }

    def _absorb_and_close(self):
        c, self.client = self.client, None
        self.frame_ids.clear()
        if c is not None:
            for k in self._totals:
                self._totals[k] += c.stats[k]
            for k in self._peaks:
                self._peaks[k] = max(self._peaks[k], c.stats[k])
            if c.caps:
                self._capture_info(c)
            c.close()

    def disable(self):
        self._absorb_and_close()

    def restart(self):
        self._absorb_and_close()
        self.restarts += 1
        c = _open_metal_backend(self.backend, self.settings)
        if c is None:
            raise MetalError('Metal worker became unavailable during restart')
        c.__enter__()
        self.client = c
        self._capture_info(c)

    def telemetry(self):
        totals = dict(self._totals)
        peaks = dict(self._peaks)
        info = dict(self._last_info)
        if self.client is not None:
            for k in totals:
                totals[k] += self.client.stats[k]
            for k in peaks:
                peaks[k] = max(peaks[k], self.client.stats[k])
            info = {
                'protocol': self.client.caps['protocol'],
                'device': self.client.caps['device'],
                'pressure': self.client.pressure,
                'effective_budget_bytes': self.client.limit,
                'recommended_working_set': self.client.caps['recommended_working_set'],
                'physical_memory': self.client.caps['physical_memory'],
            }
        if not info:
            return None
        return {
            **info,
            **totals,
            **peaks,
            'restarts': self.restarts,
            'fallback_count': len(self.fallbacks),
            'fallbacks': list(self.fallbacks),
        }


def _reconstruct_tile_metal(origin, vol, frames, confidence, cache, metal_client, frame_ids):
    low = np.asarray(vol.lower)
    high = low + np.asarray(vol.shape) * vol.voxel
    visible_specs = []
    for folder, m, K, T, P, w, h, snapshots in frames:
        P_d = m.get('_P_depth', P)
        if not visible(P_d, w, h, low, high, vol.trunc):
            continue
        desc = m['depth']
        wd, hd = int(desc['width']), int(desc['height'])
        fid = frame_ids.get(folder)
        if fid is None:
            fid = len(frame_ids) + 1
            frame_ids[folder] = fid
        visible_specs.append((fid, folder, m, K, m.get('_T_depth', T), w, h, wd, hd, snapshots))
    if not visible_specs:
        return 0

    # Prepare/reset the reusable tile workspace first so available frame budget is exact.
    metal_client.begin_tile(vol)
    avail = metal_client.limit - metal_client.workspace
    max_views = int(metal_client.caps['max_views'])

    batches = []
    current = []
    seen_in_batch = {}
    batch_bytes = 0
    for item in visible_specs:
        fid, _, _, _, _, _, _, wd, hd, _ = item
        cost = metal_client.frame_charge(wd, hd)
        if cost > avail:
            raise MetalBudgetError('Single frame exceeds available Metal working-set budget')
        add_bytes = 0 if fid in seen_in_batch else cost
        if current and (len(current) >= max_views or batch_bytes + add_bytes > avail):
            batches.append(current)
            current = []
            seen_in_batch = {}
            batch_bytes = 0
            add_bytes = cost
        current.append(item)
        seen_in_batch[fid] = cost
        batch_bytes += add_bytes
    if current:
        batches.append(current)

    for batch in batches:
        reg_entries = []
        batch_fids = set()
        view_specs = []
        for fid, folder, m, K, T_d, w, h, wd, hd, snapshots in batch:
            if fid not in batch_fids:
                batch_fids.add(fid)
                reg_entries.append((
                    fid, wd, hd,
                    lambda f=folder, meta=m, sn=snapshots: _load_rasters(f, meta, sn, cache),
                ))
            view_specs.append((fid, K, T_d, w, h, wd, hd))
        metal_client.register_batch(reg_entries)
        metal_client.accumulate(vol, view_specs, confidence)

    metal_client.finish_tile(vol, len(visible_specs))
    return len(visible_specs)


def reconstruct_tile(origin, shape, tile, voxel, frames, confidence, min_weight, cache=None, metal_client=None, frame_ids=None, backend='dense', sparse_out_of_core=False):
    low = np.asarray(tile['halo_lo'])
    high = np.asarray(tile['halo_hi'])
    used = 0
    if backend == 'sparse' and metal_client is None:
        svol = SparseVolume.from_grid(origin, low, high, voxel, out_of_core=sparse_out_of_core)
        try:
            for folder, m, K, T, P, w, h, snapshots in frames:
                P_d = m.get('_P_depth', P)
                if not visible(P_d, w, h, origin + low * voxel, origin + high * voxel, svol.trunc):
                    continue
                d, c = _load_rasters(folder, m, snapshots, cache)
                svol.integrate(d, c, K, m.get('_T_depth', T), (w, h), confidence)
                used += 1
            try:
                v, f = svol.mesh(min_weight, grid_coordinates=True)
            except NoSurface:
                return np.empty((0, 3)), np.empty((0, 3), int), used
            v, f = select_faces(v + low, f, tile['lo'], tile['hi'], shape)
            return origin + v * voxel, f, used
        finally:
            svol.close()

    vol = Volume.from_grid(origin, low, high, voxel)
    if metal_client is not None:
        if frame_ids is None:
            frame_ids = {}
        used = _reconstruct_tile_metal(origin, vol, frames, confidence, cache, metal_client, frame_ids)
    else:
        for folder, m, K, T, P, w, h, snapshots in frames:
            P_d = m.get('_P_depth', P)
            if not visible(P_d, w, h, origin + low * voxel, origin + high * voxel, vol.trunc):
                continue
            d, c = _load_rasters(folder, m, snapshots, cache)
            vol.integrate(d, c, K, m.get('_T_depth', T), (w, h), confidence)
            used += 1
    try:
        v, f = vol.mesh(min_weight, grid_coordinates=True)
    except NoSurface:
        return np.empty((0, 3)), np.empty((0, 3), int), used
    v, f = select_faces(v + low, f, tile['lo'], tile['hi'], shape)
    return origin + v * voxel, f, used


def _reconstruct_tile_managed(origin, shape, tile, voxel, frames, confidence, min_weight, cache, manager, sparse_out_of_core=False):
    if manager.backend == 'sparse':
        v, f, used = reconstruct_tile(
            origin, shape, tile, voxel, frames, confidence, min_weight, cache,
            backend='sparse', sparse_out_of_core=sparse_out_of_core,
        )
        return v, f, used, 'sparse', None
    if manager.client is None:
        v, f, used = reconstruct_tile(origin, shape, tile, voxel, frames, confidence, min_weight, cache)
        return v, f, used, 'cpu', None
    try:
        v, f, used = reconstruct_tile(
            origin, shape, tile, voxel, frames, confidence, min_weight, cache,
            metal_client=manager.client, frame_ids=manager.frame_ids,
        )
        return v, f, used, 'metal', None
    except MetalBudgetError as exc:
        if manager.backend == 'metal':
            raise
        reason = str(exc)
    except MetalError as exc:
        first_reason = str(exc)
        try:
            manager.restart()
            v, f, used = reconstruct_tile(
                origin, shape, tile, voxel, frames, confidence, min_weight, cache,
                metal_client=manager.client, frame_ids=manager.frame_ids,
            )
            return v, f, used, 'metal', None
        except MetalBudgetError as exc2:
            if manager.backend == 'metal':
                raise
            reason = str(exc2)
        except MetalError as exc2:
            if manager.backend == 'metal':
                raise
            manager.disable()
            reason = f'{first_reason}; retry failed: {exc2}'
    manager.fallbacks.append({'tile_id': tile['id'], 'reason': reason})
    v, f, used = reconstruct_tile(origin, shape, tile, voxel, frames, confidence, min_weight, cache)
    return v, f, used, 'cpu', reason


def _tileset_backend(manager, computed_backends):
    if manager.fallbacks:
        return 'metal_with_cpu_fallback'
    if 'sparse' in computed_backends:
        return 'sparse'
    if 'metal' in computed_backends or manager.client is not None:
        return 'metal'
    return 'cpu'


def _verify_existing_tile(folder, tile, expected_fingerprint=None):
    meta = folder / 'tile.json'
    r = json.loads(meta.read_text())
    if any(r[k] != v for k, v in tile.items()):
        raise ValueError('Existing tile metadata mismatch')
    if expected_fingerprint is not None and 'reconstruction_fingerprint' in r:
        if r['reconstruction_fingerprint'] != expected_fingerprint:
            raise ValueError('Existing tile fingerprint mismatch (inputs/alignment changed)')
    if r['state'] == 'mesh':
        if sha(folder / 'mesh.ply') != r['sha256']:
            raise ValueError('Existing tile checksum mismatch')
    elif r['state'] != 'empty':
        raise ValueError('Invalid tile state')
    return r


def run(captures, output, bounds, voxel=.02, cells=96, halo=4, network=None, confidence=2, min_weight=2., frame_step=1, progress=None, backend='auto', metal_settings=None, profile_provenance=None, weld_seams=False, sparse_out_of_core=False):
    if confidence not in (0, 1, 2) or not math.isfinite(min_weight) or min_weight <= 0:
        raise ValueError('Invalid confidence or weight')
    captures = [Path(p).resolve() for p in captures]
    output = Path(output).resolve()
    if any(output == p or p in output.parents for p in captures):
        raise ValueError('Output must be outside source captures')
    origin, shape, tiles = plan_tiles(bounds, voxel, cells, halo)
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frames, sources = index_frames(captures, network, frame_step)
        norm_backend = 'cpu' if backend == 'dense' else backend
        backend_prov = {'requested_backend': backend, 'resolved_preference': norm_backend}
        config = {
            'schema_version': 1, 'origin_m': origin.tolist(), 'cell_shape': shape.tolist(),
            'voxel_m': voxel, 'tile_cells': cells, 'halo_cells': halo, 'confidence': confidence,
            'min_weight': min_weight, 'frame_step': frame_step, 'sources': sources,
            'reference': network['reference'] if network else captures[0].name,
        }
        if profile_provenance is not None:
            config['config_provenance'] = profile_provenance
        cfg_fp = compute_reconstruction_fingerprint(config, backend_provenance={'backend': norm_backend})
        p = output / 'config.json'
        if p.exists():
            old_cfg = json.loads(p.read_text())
            if old_cfg != config:
                raise ValueError('Inputs/settings changed; use a new output directory')
        else:
            atomic_json(p, config)

        tileset_path = output / 'tileset.json'
        if tileset_path.is_file() and all((output / tile['id']).exists() for tile in tiles):
            for tile in tiles:
                tile_fp = compute_reconstruction_fingerprint(config, tile=tile, backend_provenance={'backend': norm_backend})
                _verify_existing_tile(output / tile['id'], tile, expected_fingerprint=tile_fp)
            existing = json.loads(tileset_path.read_text())
            if backend in ('metal', 'cpu', 'sparse') and existing.get('backend') != backend:
                raise ValueError('Existing tileset backend mismatch; use a new output directory')
            return existing

        trunc = 4.0 * float(voxel)
        halo_aabbs = [
            (origin + np.asarray(t['halo_lo'], float) * voxel, origin + np.asarray(t['halo_hi'], float) * voxel)
            for t in tiles
        ]
        tile_frame_map = index_frames_to_aabbs(
            frames, halo_aabbs, trunc, visible,
            P_getter=lambda fr: fr[1].get('_P_depth', fr[4]),
        )

        records = []
        computed_backends = []
        raster_cache = OrderedDict()
        with _MetalSessionManager(norm_backend, metal_settings) as manager:
            for idx, tile in enumerate(tiles, 1):
                folder = output / tile['id']
                cand_frames = [frames[fi] for fi in tile_frame_map[idx - 1]]
                if folder.exists():
                    r = _verify_existing_tile(folder, tile)
                    tile_backend = r.get('backend', 'cpu')
                    computed_backends.append(tile_backend)
                else:
                    stage = output / ('.' + tile['id'] + '-' + uuid4().hex)
                    stage.mkdir()
                    try:
                        v, f, used, tile_backend, fb_reason = _reconstruct_tile_managed(
                            origin, shape, tile, voxel, cand_frames, confidence, min_weight,
                            raster_cache, manager, sparse_out_of_core=sparse_out_of_core,
                        )
                        computed_backends.append(tile_backend)
                        own = validate_tile_ownership(v, f, tile, origin, shape, voxel)
                        tile_fp = compute_reconstruction_fingerprint(
                            config, tile=tile, backend_provenance={'backend': norm_backend},
                        )
                        r = {
                            **tile, 'state': 'mesh' if len(f) else 'empty', 'frames_integrated': used,
                            'vertices': len(v), 'triangles': len(f),
                            'bounds_m': (origin + np.array([tile['lo'], tile['hi']]) * voxel).tolist(),
                            'backend': tile_backend,
                            'fingerprint_version': FINGERPRINT_VERSION,
                            'reconstruction_fingerprint': tile_fp,
                            'ownership_valid': bool(own['valid']),
                        }
                        if fb_reason:
                            r['fallback_reason'] = fb_reason
                        if len(f):
                            write_mesh(stage / 'mesh.ply', v, f)
                            r['sha256'] = sha(stage / 'mesh.ply')
                            r['uri'] = tile['id'] + '/mesh.ply'
                        atomic_json(stage / 'tile.json', r)
                        stage.rename(folder)
                    finally:
                        shutil.rmtree(stage, ignore_errors=True)
                records.append(r)
                if progress is not None:
                    progress(idx, len(tiles), f"TSDF tile {idx}/{len(tiles)} [{tile_backend}] ({r['state']})")
                print(tile['id'], r['state'], r['triangles'], flush=True)
            used_backend = _tileset_backend(manager, computed_backends)
            telemetry = manager.telemetry()
        result = {
            **config, 'state': 'complete', 'backend': used_backend,
            'fingerprint_version': FINGERPRINT_VERSION,
            'reconstruction_fingerprint': cfg_fp,
            'backend_provenance': {**backend_prov, 'executed_backend': used_backend},
            'tiles': records, 'triangles': sum(r['triangles'] for r in records),
        }
        if telemetry is not None:
            result['metal_settings'] = {
                'policy': manager.settings.policy,
                'budget_mib': manager.settings.budget_mib,
                'timeout_s': manager.settings.timeout_s,
            }
            result['metal_telemetry'] = telemetry
        atomic_json(tileset_path, result)
        if weld_seams:
            result['seam_welding'] = weld_tile_seams(output)
            result = json.loads(tileset_path.read_text())
        result['boundary_consistency'] = check_boundary_consistency(output)
        atomic_json(tileset_path, result)
        return result


def extend_tiles(base_tiles, captures, output, bounds=None, network=None, progress=None, backend='auto', metal_settings=None):
    """Incrementally integrate new capture(s) onto an existing verified TSDF tileset.

    Untouched tiles whose halo AABB is not intersected by any new frame are reused
    directly after SHA-256 verification without recomputing TSDF or Marching Cubes.
    """
    base_dir = Path(base_tiles).resolve()
    output = Path(output).resolve()
    captures = [Path(p).resolve() for p in captures]
    if output == base_dir or base_dir in output.parents or output.exists():
        raise ValueError('Use a new output directory outside base tiles')
    if any(output == p or p in output.parents for p in captures):
        raise ValueError('Output must be outside source captures')
    base_manifest = base_dir / 'tileset.json'
    base = json.loads(base_manifest.read_text())
    if base.get('schema_version') != 1 or base.get('state') != 'complete':
        raise ValueError('Expected complete base TSDF tileset')
    voxel = float(base['voxel_m'])
    cells = int(base['tile_cells'])
    halo = int(base['halo_cells'])
    confidence = int(base['confidence'])
    min_weight = float(base['min_weight'])
    frame_step = int(base['frame_step'])
    base_origin = np.asarray(base['origin_m'], float)
    base_shape = np.asarray(base['cell_shape'], int)
    base_sources = {s['name']: s for s in base['sources']}
    cap_by_name = {c.name: c for c in captures}
    if not set(base_sources).issubset(cap_by_name):
        raise ValueError('Base tileset captures must remain included')
    ordered_captures = [cap_by_name[s['name']] for s in base['sources']] + [
        c for c in captures if c.name not in base_sources
    ]
    new_names = {c.name for c in ordered_captures if c.name not in base_sources}
    if bounds is None:
        origin = base_origin.copy()
        shape = base_shape.copy()
    else:
        b = np.asarray(bounds, float)
        if b.shape != (6,) or not np.isfinite(b).all() or np.any(b[3:] <= b[:3]):
            raise ValueError('Invalid ROI bounds')
        tile_m = cells * voxel
        min_tile = np.floor((np.minimum(b[:3], base_origin) - base_origin) / tile_m + 1e-9).astype(int)
        origin = base_origin + min_tile * tile_m
        hi_ref = np.maximum(b[3:], base_origin + base_shape * voxel)
        ratio = (hi_ref - origin) / voxel
        nearest = np.rint(ratio)
        ratio = np.where(np.abs(ratio - nearest) <= 1e-9, nearest, ratio)
        shape = np.array([max(1, math.ceil(float(x))) for x in ratio], dtype=int)
    counts = tuple(math.ceil(int(n) / cells) for n in shape)
    if math.prod(counts) > 10000 or (cells + 2 * halo + 1) ** 3 > 8_000_000:
        raise ValueError('Tile count or per-tile voxel budget exceeded')
    tiles = []
    for i in itertools.product(*(range(n) for n in counts)):
        lo = np.array(i) * cells
        hi = np.minimum(lo + cells, shape)
        tiles.append({
            'id': 'tile-' + '-'.join(map(str, i)),
            'lo': lo.tolist(), 'hi': hi.tolist(),
            'halo_lo': np.maximum(0, lo - halo).tolist(),
            'halo_hi': np.minimum(shape, hi + halo).tolist(),
        })
    frames, sources = index_frames(ordered_captures, network, frame_step)
    for src in sources[:len(base['sources'])]:
        bsrc = base_sources[src['name']]
        if (
            src['sha256'] != bsrc['sha256']
            or not np.allclose(src['transform'], bsrc['transform'], atol=1e-9)
            or src.get('submap_corrections') != bsrc.get('submap_corrections')
        ):
            raise ValueError(f"Base capture or transform changed: {src['name']}")
    new_frames = [fr for fr in frames if any(p.name in new_names for p in fr[0].parents)]
    trunc = 4 * voxel
    # Key base tiles by their metric physical bounds_m rounded to 0.1 mm for exact lattice lookup.
    base_tile_map = {}
    for bt in base['tiles']:
        key = tuple(np.rint(np.asarray(bt['bounds_m'], float).ravel() * 10000).astype(int))
        base_tile_map[key] = bt
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {
            'schema_version': 1, 'origin_m': origin.tolist(), 'cell_shape': shape.tolist(),
            'voxel_m': voxel, 'tile_cells': cells, 'halo_cells': halo, 'confidence': confidence,
            'min_weight': min_weight, 'frame_step': frame_step, 'sources': sources,
            'reference': network['reference'] if network else ordered_captures[0].name,
        }
        atomic_json(output / 'config.json', config)
        norm_backend = 'cpu' if backend == 'dense' else backend
        cfg_fp = compute_reconstruction_fingerprint(config, backend_provenance={'backend': norm_backend})
        halo_aabbs = [
            (origin + np.asarray(t['halo_lo'], float) * voxel, origin + np.asarray(t['halo_hi'], float) * voxel)
            for t in tiles
        ]
        touched_new_map = index_frames_to_aabbs(
            new_frames, halo_aabbs, trunc, visible,
            P_getter=lambda fr: fr[1].get('_P_depth', fr[4]),
        )
        all_tile_frame_map = index_frames_to_aabbs(
            frames, halo_aabbs, trunc, visible,
            P_getter=lambda fr: fr[1].get('_P_depth', fr[4]),
        )
        records = []
        reused = 0
        recomputed = 0
        computed_backends = []
        raster_cache = OrderedDict()
        with _MetalSessionManager(norm_backend, metal_settings) as manager:
            for idx, tile in enumerate(tiles, 1):
                folder = output / tile['id']
                bounds_m = (origin + np.array([tile['lo'], tile['hi']]) * voxel).tolist()
                bkey = tuple(np.rint(np.asarray(bounds_m, float).ravel() * 10000).astype(int))
                touched_by_new = bool(touched_new_map[idx - 1])
                cand_frames = [frames[fi] for fi in all_tile_frame_map[idx - 1]]
                bt = base_tile_map.get(bkey)
                can_reuse = (
                    not touched_by_new
                    and bt is not None
                    and np.allclose(origin + np.asarray(tile['halo_lo']) * voxel,
                                    base_origin + np.asarray(bt['halo_lo']) * voxel, atol=1e-7)
                    and np.allclose(origin + np.asarray(tile['halo_hi']) * voxel,
                                    base_origin + np.asarray(bt['halo_hi']) * voxel, atol=1e-7)
                )
                stage = output / ('.' + tile['id'] + '-' + uuid4().hex)
                stage.mkdir()
                try:
                    if can_reuse:
                        tile_backend = bt.get('backend', base.get('backend', 'cpu'))
                        r = {
                            **tile, 'state': bt['state'], 'frames_integrated': bt['frames_integrated'],
                            'vertices': bt['vertices'], 'triangles': bt['triangles'], 'bounds_m': bounds_m,
                            'backend': tile_backend,
                        }
                        if bt.get('fallback_reason'):
                            r['fallback_reason'] = bt['fallback_reason']
                        if bt['state'] == 'mesh':
                            src_ply = base_dir / bt['id'] / 'mesh.ply'
                            if sha(src_ply) != bt['sha256']:
                                raise ValueError('Base tile checksum mismatch')
                            shutil.copyfile(src_ply, stage / 'mesh.ply')
                            r['sha256'] = bt['sha256']
                            r['uri'] = tile['id'] + '/mesh.ply'
                        atomic_json(stage / 'tile.json', r)
                        stage.rename(folder)
                        reused += 1
                    else:
                        v, f, used, tile_backend, fb_reason = _reconstruct_tile_managed(
                            origin, shape, tile, voxel, cand_frames, confidence, min_weight, raster_cache, manager,
                        )
                        computed_backends.append(tile_backend)
                        r = {
                            **tile, 'state': 'mesh' if len(f) else 'empty', 'frames_integrated': used,
                            'vertices': len(v), 'triangles': len(f), 'bounds_m': bounds_m,
                            'backend': tile_backend,
                            'fingerprint_version': FINGERPRINT_VERSION,
                            'reconstruction_fingerprint': compute_reconstruction_fingerprint(
                                config, tile=tile, backend_provenance={'backend': norm_backend},
                            ),
                        }
                        if fb_reason:
                            r['fallback_reason'] = fb_reason
                        if len(f):
                            write_mesh(stage / 'mesh.ply', v, f)
                            r['sha256'] = sha(stage / 'mesh.ply')
                            r['uri'] = tile['id'] + '/mesh.ply'
                        atomic_json(stage / 'tile.json', r)
                        stage.rename(folder)
                        recomputed += 1
                finally:
                    shutil.rmtree(stage, ignore_errors=True)
                records.append(r)
                if progress is not None:
                    progress(idx, len(tiles), f"Extending TSDF tile {idx}/{len(tiles)} [{tile_backend}] ({'reused' if can_reuse else r['state']})")
            used_backend = _tileset_backend(manager, computed_backends)
            telemetry = manager.telemetry()
        result = {
            **config, 'state': 'complete', 'backend': used_backend, 'tiles': records,
            'fingerprint_version': FINGERPRINT_VERSION,
            'reconstruction_fingerprint': cfg_fp,
            'triangles': sum(r['triangles'] for r in records),
            'base_tileset_sha256': sha(base_manifest),
            'reused_tiles': reused, 'recomputed_tiles': recomputed,
        }
        if telemetry is not None:
            result['metal_settings'] = {
                'policy': manager.settings.policy,
                'budget_mib': manager.settings.budget_mib,
                'timeout_s': manager.settings.timeout_s,
            }
            result['metal_telemetry'] = telemetry
        atomic_json(output / 'tileset.json', result)
        result['boundary_consistency'] = check_boundary_consistency(output)
        atomic_json(output / 'tileset.json', result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures', nargs='+', type=Path)
    parser.add_argument('--network', type=Path)
    parser.add_argument('--bounds', nargs=6, type=float, required=True)
    parser.add_argument('--voxel-mm', type=float, default=20)
    parser.add_argument('--tile-cells', type=int, default=96)
    parser.add_argument('--halo-cells', type=int, default=4)
    parser.add_argument('--frame-step', type=int, default=1)
    parser.add_argument('--confidence', type=int, choices=[0, 1, 2], default=2)
    parser.add_argument('--backend', choices=['auto', 'metal', 'cpu', 'sparse', 'dense'], default='auto')
    parser.add_argument('--weld-seams', action='store_true')
    parser.add_argument('--metal-policy', choices=['Automatic', 'Conservative', 'Balanced', 'Performance', 'Custom'], default='Automatic')
    parser.add_argument('--metal-budget-mib', type=float, default=None)
    parser.add_argument('--metal-timeout', type=float, default=30.0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    network = json.loads(args.network.read_text()) if args.network else None
    if network is not None:
        validate_saved_network(network)
    ms = MetalSettings(policy=args.metal_policy, budget_mib=args.metal_budget_mib, timeout_s=args.metal_timeout)
    run(
        args.captures, args.output, args.bounds, args.voxel_mm / 1000, args.tile_cells, halo=args.halo_cells,
        confidence=args.confidence, network=network, frame_step=args.frame_step,
        backend=args.backend, metal_settings=ms, weld_seams=args.weld_seams,
    )

if __name__=='__main__': main()
