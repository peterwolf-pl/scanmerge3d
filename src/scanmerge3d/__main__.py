import argparse
import json
from pathlib import Path
from .appearance import export as export_scene
from .benchmarks import run_benchmark_suite
from .estimator import estimate_reconstruction_workload
from .exporters import ALL_EXPORT_FORMATS, export_scene_bundle
from .field_validation import create_two_room_protocol_template, evaluate_two_room_validation
from .gaussian_splats import build_experimental_splats
from .lod import export_lod
from .markers import write_sheet
from .reconstruction_profiles import OPERATION_MODES, resolve_reconstruction_profile
from .refinement_gate import validate_saved_network
from .registration import align_tags
from .tiles import run as run_tiles
from .validation_workspace import generate_validation_report


def main():
    parser = argparse.ArgumentParser(prog='scanmerge3d')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('markers', help='Print an A4 AprilTag sheet')
    p.add_argument('--first-id', type=int, default=0)
    p.add_argument('--count', type=int, default=20)
    p.add_argument('--size-mm', type=float, default=50)
    p.add_argument('--output', type=Path, required=True)

    p = sub.add_parser('align', help='Register metric 3D tag corner observations')
    p.add_argument('source', type=Path)
    p.add_argument('target', type=Path)
    p.add_argument('--threshold-mm', type=float, default=15)
    p.add_argument('--output', type=Path, required=True)

    for cmd_name in ('estimate', 'reconstruct'):
        r = sub.add_parser(cmd_name, help=f'{cmd_name.capitalize()} TSDF reconstruction with Phase 5 profiles')
        r.add_argument('captures', nargs='+', type=Path)
        r.add_argument('--bounds', nargs=6, type=float, required=True)
        r.add_argument('--profile', choices=['preview', 'standard', 'high', 'ultra', 'custom', 'auto_hardware'], default='standard')
        r.add_argument('--operation-mode', choices=list(OPERATION_MODES), default='full')
        r.add_argument('--voxel-mm', type=float, default=None)
        r.add_argument('--tile-cells', type=int, default=None)
        r.add_argument('--halo-cells', type=int, default=None)
        r.add_argument('--frame-step', type=int, default=None)
        r.add_argument('--confidence', type=int, choices=[0, 1, 2], default=None)
        r.add_argument('--atlas-size', type=int, default=None)
        r.add_argument('--backend', choices=['auto', 'metal', 'cpu', 'sparse', 'dense'], default=None)
        r.add_argument('--appearance-mode', choices=['uv', 'vertex', 'none'], default='uv')
        r.add_argument('--tag-mask-mode', choices=['archival', 'prefer_clean', 'strict_clean'], default='prefer_clean')
        r.add_argument('--block-size', type=int, choices=[128, 256, 512], default=256)
        r.add_argument('--no-white-balance', action='store_true')
        r.add_argument('--multi-band', action='store_true')
        r.add_argument('--compress-ktx2', action='store_true')
        r.add_argument('--network', type=Path, default=None)
        r.add_argument('--weld-seams', action='store_true')
        if cmd_name == 'reconstruct':
            r.add_argument('--tiles-dir', type=Path, required=True)
            r.add_argument('--scene-dir', type=Path, default=None)

    val_p = sub.add_parser('validate', help='Generate an independent measurement accuracy report')
    val_p.add_argument('measurements', type=Path)
    val_p.add_argument('--network', type=Path, default=None)

    exp_p = sub.add_parser('export', help='Export validated archival and visualization scene formats')
    exp_p.add_argument('scene_dir', type=Path)
    exp_p.add_argument('output_dir', type=Path)
    exp_p.add_argument('--formats', nargs='+', default=list(ALL_EXPORT_FORMATS))
    exp_p.add_argument('--section-axis', choices=['x', 'y', 'z'], default='y')
    exp_p.add_argument('--section-coord-m', type=float, default=0.0)

    sp_p = sub.add_parser('splats', help='Build experimental photorealistic Gaussian Splats (non-metric)')
    sp_p.add_argument('output_dir', type=Path)
    sp_p.add_argument('captures', nargs='+', type=Path)
    sp_p.add_argument('--network', type=Path, default=None)
    sp_p.add_argument('--frame-step', type=int, default=2)
    sp_p.add_argument('--max-gaussians', type=int, default=120000)

    bm_p = sub.add_parser('benchmark', help='Run reproducible multi-scale synthetic scaling benchmarks')
    bm_p.add_argument('--scales', nargs='+', type=int, default=[100, 1000])
    bm_p.add_argument('--output', type=Path, default=None)

    fv_p = sub.add_parser('field-validate', help='Evaluate two-room physical museum field validation protocol')
    fv_p.add_argument('survey_json', nargs='?', type=Path, default=None)
    fv_p.add_argument('--template', action='store_true')

    args = parser.parse_args()
    if args.command == 'benchmark':
        res = run_benchmark_suite(tuple(args.scales), output_json=args.output)
        print(json.dumps(res, indent=2))
        return
    if args.command == 'field-validate':
        if args.template or args.survey_json is None:
            print(json.dumps(create_two_room_protocol_template(), indent=2))
            return
        payload = json.loads(args.survey_json.read_text(encoding='utf-8'))
        res = evaluate_two_room_validation(payload)
        print(json.dumps(res, indent=2))
        if not res['field_validation_passed']:
            raise SystemExit(2)
        return
    if args.command == 'export':
        res = export_scene_bundle(
            args.scene_dir,
            args.output_dir,
            args.formats,
            section_axis=args.section_axis,
            section_coord_m=args.section_coord_m,
        )
        print(json.dumps(res, indent=2))
        return
    if args.command == 'splats':
        net = json.loads(args.network.read_text()) if args.network else None
        if net is not None:
            validate_saved_network(net)
        res = build_experimental_splats(
            args.captures,
            args.output_dir,
            network=net,
            frame_step=args.frame_step,
            max_gaussians=args.max_gaussians,
        )
        print(json.dumps(res, indent=2))
        return
    if args.command == 'validate':
        ms = json.loads(args.measurements.read_text())
        items = ms.get('measurements', ms) if isinstance(ms, dict) else ms
        fitted = {}
        uncertainty = {}
        if args.network:
            net = json.loads(args.network.read_text())
            sm = net.get('submap_metrics') or {}
            fitted['submap_reproj_rmse_px'] = sm.get('final_reproj_rmse_px')
            fitted['submap_icp_rmse_m'] = sm.get('final_icp_rmse_m')
            uncertainty = {
                'ba_condition_number': sm.get('condition_number'),
                'mean_translation_sigma_m': sm.get('mean_translation_sigma_m'),
                'mean_rotation_sigma_deg': sm.get('mean_rotation_sigma_deg'),
            }
        print(json.dumps(generate_validation_report(items, fitted_residuals=fitted, uncertainty_indicators=uncertainty), indent=2))
        return
    if args.command == 'markers':
        if not 1 <= args.count <= 587:
            parser.error('count must be 1..587')
        print(write_sheet(args.output, range(args.first_id, args.first_id + args.count), args.size_mm))
    elif args.command == 'align':
        def read(path):
            data = json.loads(path.read_text())
            if data.get('units') != 'm' or data.get('family') != 'tag36h11':
                raise ValueError('Expected tag36h11 observations in meters')
            return data['corners']
        result = align_tags(read(args.source), read(args.target), args.threshold_mm / 1000)
        with args.output.open('x') as f:
            json.dump(result, f, indent=2)
            f.write('\n')
    else:
        network = json.loads(args.network.read_text()) if args.network else None
        if network is not None:
            validate_saved_network(network)
        overrides = {
            'voxel_mm': args.voxel_mm,
            'tile_cells': args.tile_cells,
            'halo_cells': args.halo_cells,
            'frame_step': args.frame_step,
            'min_confidence': args.confidence,
            'atlas_size': args.atlas_size,
            'tsdf_backend': args.backend,
        }
        cfg = resolve_reconstruction_profile(args.profile, overrides=overrides)
        app_mode = 'none' if args.operation_mode == 'geometry_only' else args.appearance_mode
        if args.command == 'estimate':
            est = estimate_reconstruction_workload(
                args.captures, args.bounds, voxel_m=cfg['voxel_mm'] / 1000.0,
                tile_cells=cfg['tile_cells'], halo_cells=cfg['halo_cells'],
                frame_step=cfg['frame_step'], atlas_size=cfg['atlas_size'],
                appearance_mode=app_mode, tsdf_backend=cfg['tsdf_backend'],
                network=network, operation_mode=args.operation_mode,
            )
            print(json.dumps({'profile': cfg, 'estimate': est}, indent=2))
        else:
            tiles_res = run_tiles(
                args.captures, args.tiles_dir, args.bounds,
                voxel=cfg['voxel_mm'] / 1000.0, cells=cfg['tile_cells'], halo=cfg['halo_cells'],
                confidence=cfg['min_confidence'], frame_step=cfg['frame_step'],
                network=network, backend=cfg['tsdf_backend'],
                profile_provenance=cfg, weld_seams=args.weld_seams,
            )
            out = {'tiles': tiles_res}
            if args.scene_dir is not None:
                if app_mode in ('uv', 'vertex'):
                    out['scene'] = export_scene(
                        args.tiles_dir, args.captures, args.scene_dir,
                        mode=app_mode, atlas_size=cfg['atlas_size'],
                        tag_mask_mode=args.tag_mask_mode,
                        block_size=args.block_size,
                        white_balance=not args.no_white_balance,
                        multi_band=args.multi_band,
                        compress_ktx2=args.compress_ktx2,
                    )
                else:
                    out['scene'] = export_lod(args.tiles_dir, args.scene_dir)
            print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
