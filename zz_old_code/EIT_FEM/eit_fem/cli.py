"""Command-line entry point; outputs are never silently overwritten."""
import argparse
from pathlib import Path
import time
import numpy as np
from .config import load_config, scaled_mesh_config
from .mesh import generate_mesh
from .solver import CEMSystem, parameters, protocol_currents, measurement_arrays, diagnostics
from .output import json_write, save_results


def run(cfg, output, verbose=False):
    if "phantoms" in cfg:
        from .phantom_workflow import run_scene
        return run_scene(cfg, output, verbose)
    folder = Path(output)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"Output directory is not empty: {folder}. Choose a new --output directory.")
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    print("Meshing 3D geometry ...", flush=True)
    mesh = generate_mesh(cfg, folder/"mesh.msh", verbose)
    print(f"{len(mesh.points):,} nodes, {len(mesh.tetrahedra):,} tetrahedra; assembling CEM ...", flush=True)
    gamma, z = parameters(cfg)
    system = CEMSystem(mesh, gamma, z, order=cfg["physics"]["fem_order"])
    print("Solving all current patterns with one factorization ...", flush=True)
    solution = system.solve(protocol_currents(cfg))
    data = measurement_arrays(solution, cfg)
    diag = diagnostics(system, solution, data, cfg)
    save_results(folder, cfg, mesh, system, solution, data, diag, time.perf_counter()-start)
    print(f"V_peak max = {diag['voltage_peak_max_v']:.6g} V; "
          f"current error = {diag['electrode_current_max_relative_error']:.2e}; "
          f"reciprocity error = {diag['reciprocity_relative_error']:.2e}", flush=True)
    print(f"Saved: {folder.resolve()}", flush=True)
    if not diag["consistency_passed"]:
        raise RuntimeError("Numerical consistency checks FAILED; see metadata.json")
    return data, diag


def convergence(cfg, output, scales, verbose=False):
    if len(scales) < 2 or any(a <= b for a, b in zip(scales, scales[1:])):
        raise ValueError("Give >= 2 strictly decreasing positive mesh scales, e.g. 1.4 1.0 0.7")
    folder = Path(output)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Convergence output directory is not empty")
    folder.mkdir(parents=True, exist_ok=True)
    previous = None
    report = []
    for index, scale in enumerate(scales):
        data, diag = run(scaled_mesh_config(cfg, scale), folder/f"level_{index:02d}", verbose)
        record = {"mesh_scale": scale, "diagnostics": diag}
        if previous is not None:
            # Includes current electrode voltages; optional old-network mask also reported.
            v = data["voltage_complex_v"]
            delta = v-previous["voltage_complex_v"]
            mask = data["legacy_208_mask"]
            record["voltage_change_relative_l2"] = float(np.linalg.norm(delta)/np.linalg.norm(v))
            record["legacy_measurement_change_relative_l2"] = float(np.linalg.norm(delta[mask])/np.linalg.norm(v[mask]))
            record["voltage_change_max_v"] = float(np.max(np.abs(delta)))
            if 'amplitude_relative' in data:
                valid = data['valid_mask'] & previous['valid_mask']
                dx = data['amplitude_relative'][valid]-previous['amplitude_relative'][valid]
                record['normalized_change_max_abs'] = float(np.max(np.abs(dx)))
                record['normalized_change_relative_l2'] = float(np.linalg.norm(dx)/max(np.linalg.norm(data['amplitude_relative'][valid]), 1e-30))
            print(f"Change from previous mesh: {record['voltage_change_relative_l2']:.3%}", flush=True)
        previous = data
        report.append(record)
        json_write(folder/"convergence.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="3D CEM reference simulation for the EIT cell")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "convergence"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/reference.json")
        p.add_argument("--output", default=f"results/{name}")
        p.add_argument("--verbose", action="store_true", help="Show Gmsh log")
        if name == "convergence":
            p.add_argument("--scales", nargs="+", type=float, default=[1.4, 1.0, 0.7])
    for name in ('phantom', 'place', 'dataset'):
        p = sub.add_parser(name)
        p.add_argument('--config', default='configs/phantom_single.json' if name == 'phantom' else 'configs/phantom_dataset.json')
        p.add_argument('--output', default=f'results/{name}')
        p.add_argument('--verbose', action='store_true')
        p.add_argument('--save-highres', action='store_true', help='Also save fine raster (default 1024 x 1024)')
        p.add_argument('--full-fields', action='store_true', help='Save mesh and one VTU field per solve')
        if name != 'phantom':
            p.add_argument('--count', type=int, default=200)
            p.add_argument('--seed', type=int, default=20261008)
            p.add_argument('--resume', action='store_true')
        else:
            p.add_argument('--rotate-steps', type=int, default=0)
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.command == "run":
            run(cfg, args.output, args.verbose)
        elif args.command == 'convergence':
            convergence(cfg, args.output, args.scales, args.verbose)
        elif args.command == 'phantom':
            from .phantom_workflow import run_scene
            from .phantoms import rotate_scene
            run_scene(rotate_scene(cfg, args.rotate_steps), args.output, args.verbose,
                      save_highres=args.save_highres, full_fields=args.full_fields)
        else:
            from .phantom_workflow import batch
            batch(cfg, args.output, args.count, args.seed, resume=args.resume,
                  solve=args.command == 'dataset', save_highres=args.save_highres,
                  full_fields=args.full_fields, verbose=args.verbose)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    return 0
