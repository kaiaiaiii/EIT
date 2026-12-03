"""Paired FEM solves, compact datasets, geometry previews and resumable batches."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import gc
import hashlib
import json
import time
from uuid import uuid4
import numpy as np
from . import __version__
from .config import validate_config
from .mesh import generate_mesh
from .solver import CEMSystem, EPSILON_0, parameters, protocol_currents, measurement_arrays, diagnostics
from .phantoms import validate_phantoms, rasterize, sample_scene, normalize_measurements
from .output import json_write, write_vtu


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    json_write(tmp, data)
    tmp.replace(path)


def fresh_folder(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f'Output directory is not empty: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_labels(folder, cfg, save_highres=False):
    labels = rasterize(cfg)
    np.savez_compressed(folder/'target.npz', phantom_fraction=labels['phantom_fraction'],
                        dish_fraction=labels['dish_fraction'],
                        pixel_size_m=labels['pixel_size_training_m'])
    if save_highres:
        np.savez_compressed(folder/'target_highres.npz', phantom_mask=labels['phantom_mask_high'],
                            dish_mask=labels['dish_mask_high'], pixel_size_m=labels['pixel_size_high_m'])
    return labels


def preview_plot(folder, cfg, labels, normalized=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from .mesh import electrode_centers
    fig, axes = plt.subplots(1, 2 if normalized is not None else 1,
                             figsize=(11, 5) if normalized is not None else (6, 6), squeeze=False,
                             constrained_layout=True)
    ax = axes[0, 0]
    r = cfg['geometry']['diameter_m']*500
    target = labels['phantom_fraction']
    ax.imshow(np.ma.masked_where(labels['dish_fraction'] == 0, target),
              extent=[-r, r, -r, r], origin='upper', cmap='Greys', vmin=0, vmax=1,
              interpolation='nearest')
    ax.add_patch(Circle((0, 0), r, fill=False, color='0.5'))
    p, _, _ = validate_phantoms(cfg)
    for obj in p['objects']:
        ax.add_patch(Circle(np.array(obj['center_m'])*1000, obj['diameter_m']*500,
                            fill=False, color='C1', linewidth=.8))
    centers = electrode_centers(cfg)*1000
    active = cfg['protocol']['active_physical_electrodes']
    for i, physical in enumerate(active):
        x, y = centers[physical, :2]
        ax.plot(x, y, '.', color='C0')
        ax.text(x*1.10, y*1.10, str(i), ha='center', va='center', fontsize=8)
    ax.set(xlim=(-r*1.2, r*1.2), ylim=(-r*1.2, r*1.2), aspect='equal',
           xlabel='x / mm', ylabel='y / mm', title=f'{len(p["objects"])} phantom(s); active channels')
    if normalized is not None:
        ax = axes[0, 1]
        x = normalized['amplitude_relative']
        limit = max(float(np.nanmax(np.abs(x))), 1e-6)
        im = ax.imshow(np.ma.masked_invalid(x), cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set(xlabel='Voltage channel', ylabel='Ground channel', title='A / A0 - 1')
        fig.colorbar(im, ax=ax)
    fig.savefig(folder/'preview.png', dpi=160)
    plt.close(fig)


def run_scene(cfg, output, verbose=False, *, save_highres=False, full_fields=False, plots=True):
    validate_config(cfg)
    p, im, _ = validate_phantoms(cfg)
    folder = fresh_folder(output)
    started = time.perf_counter()
    from importlib.metadata import version
    import platform
    metadata = {'status': 'running', 'python': platform.python_version(),
                'libraries': {name: version(name) for name in ('numpy', 'scipy', 'gmsh', 'scikit-fem')} , 'software_version': __version__,
                'started_utc': datetime.now(timezone.utc).isoformat(),
                'object_count': len(p['objects']),
                'image_axes': 'row 0 = +y; column 0 = -x; centred square spans dish diameter',
                'normalization': 'amplitude/reference_amplitude - 1, same mesh homogeneous reference',
                'phase_reference': 'injection-electrode voltage independently for each drive step',
                'units': 'SI; amplitudes/current are PEAK, not RMS',
                'highres_saved': save_highres, 'full_fields_saved': full_fields}
    json_write(folder/'config_used.json', cfg)
    atomic_json(folder/'metadata.json', metadata)
    try:
        labels = save_labels(folder, cfg, save_highres)
        print(f'Meshing {len(p["objects"])} phantom(s) ...', flush=True)
        mesh = generate_mesh(cfg, folder/'mesh.msh' if full_fields else None, verbose)
        metadata['mesh_seconds'] = time.perf_counter()-started
        background, z = parameters(cfg)
        patterns = protocol_currents(cfg)
        print(f'{len(mesh.tetrahedra):,} tetrahedra; homogeneous reference ...', flush=True)
        system = CEMSystem(mesh, background, z, order=cfg['physics']['fem_order'])
        solution = system.solve(patterns)
        reference = measurement_arrays(solution, cfg)
        reference_diag = diagnostics(system, solution, reference, cfg)
        if full_fields:
            ground = solution.electrode_potential[0, cfg['protocol']['active_physical_electrodes'][0]]
            write_vtu(folder/'reference_field_step_00.vtu', system, solution.dof_potential[0]-ground)
        # Release the first factorization before allocating the inclusion solve.
        volumes = system.volumes.copy()
        del solution, system
        gc.collect()
        obj_gamma = cfg['medium']['conductivity_s_per_m']*p['conductivity_ratio']
        if cfg['physics']['complex_enabled']:
            obj_gamma += 1j*2*np.pi*cfg['protocol']['frequency_hz']*EPSILON_0*p['relative_permittivity']
        gamma = np.full(len(mesh.tetrahedra), background, dtype=np.result_type(background, obj_gamma))
        gamma[mesh.material_ids > 0] = obj_gamma
        if p['objects']:
            print('Solving phantom configuration (all drive patterns) ...', flush=True)
            system = CEMSystem(mesh, gamma, z, order=cfg['physics']['fem_order'])
            solution = system.solve(patterns)
            data = measurement_arrays(solution, cfg)
            diag = diagnostics(system, solution, data, cfg)
            if full_fields:
                ground = solution.electrode_potential[0, cfg['protocol']['active_physical_electrodes'][0]]
                write_vtu(folder/'phantom_field_step_00.vtu', system, solution.dof_potential[0]-ground)
            del solution, system
            gc.collect()
        else:
            data, diag = deepcopy(reference), deepcopy(reference_diag)
        normalized = normalize_measurements(data, reference, im['min_amplitude_v'])
        np.save(folder/'phantom_AP.npy', data['ap'])
        np.save(folder/'reference_AP.npy', reference['ap'])
        np.savez_compressed(folder/'measurements.npz', **data,
                            reference_voltage_complex_v=reference['voltage_complex_v'],
                            reference_ap=reference['ap'], reference_phase_valid=reference['phase_valid'])
        np.savez_compressed(folder/'normalized.npz', **normalized)
        if full_fields:
            mesh.save(folder/'mesh.npz')
        material_volumes = np.bincount(mesh.material_ids, weights=volumes, minlength=len(p['objects'])+1)
        expected = [np.pi*(o['diameter_m']/2)**2*cfg['geometry']['height_m'] for o in p['objects']]
        volume_error = [float(abs(material_volumes[i+1]/v-1)) for i, v in enumerate(expected)]
        diag['phantom_volume_relative_errors'] = volume_error
        diag['material_volumes_m3'] = material_volumes.tolist()
        diag['normalized_amplitude_max_abs'] = float(np.nanmax(np.abs(normalized['amplitude_relative'])))
        metadata.update(reference_diagnostics=reference_diag, diagnostics=diag,
                        background_admittivity=[float(np.real(background)), float(np.imag(background))],
                        phantom_admittivity=[float(np.real(obj_gamma)), float(np.imag(obj_gamma))],
                        area_fraction_exact=float(sum(o['diameter_m']**2 for o in p['objects'])/cfg['geometry']['diameter_m']**2),
                        area_fraction_raster=float(labels['phantom_fraction'].sum()/labels['dish_fraction'].sum()))
        if not reference_diag['consistency_passed'] or not diag['consistency_passed']:
            raise RuntimeError('FEM conservation/reciprocity/residual checks failed; sample is invalid')
        if volume_error and max(volume_error) > .02:
            raise RuntimeError('Phantom mesh volume differs by >2% from CAD; refine phantom_size_m')
        if plots:
            preview_plot(folder, cfg, labels, normalized)
        metadata.update(status='complete', elapsed_s=time.perf_counter()-started)
        atomic_json(folder/'metadata.json', metadata)
        print(f'Saved {folder}; elapsed {metadata["elapsed_s"]:.1f} s', flush=True)
        # Legacy convergence command can also assess phantom voltage convergence.
        data.update(normalized)
        return data, diag
    except BaseException as exc:
        metadata.update(status='failed', error=f'{type(exc).__name__}: {exc}', elapsed_s=time.perf_counter()-started)
        atomic_json(folder/'metadata.json', metadata)
        raise


def _signature(cfg, seed, mode, save_highres, full_fields):
    recipe = {'config': cfg, 'seed': seed, 'mode': mode, 'version': __version__,
              'save_highres': save_highres, 'full_fields': full_fields}
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest()


def batch(cfg, output, count=200, seed=20261008, *, resume=False, solve=True,
          save_highres=False, full_fields=False, verbose=False):
    """One deterministic geometry per index; each sample committed by rename.

    Interrupted .partial-* directories are retained for diagnosis and ignored
    on resume. A lock prevents simultaneous writers; after a hard kill the
    stale lock must be removed manually, after checking no worker is running.
    """
    validate_config(cfg)
    if type(count) is not int or count < 1 or type(seed) is not int or seed < 0:
        raise ValueError('count must be >=1 and seed >=0, both integers')
    if validate_phantoms(cfg)[0]['objects']:
        raise ValueError('Batch generation needs phantoms.objects=[]; individual objects would otherwise be discarded')
    out = Path(output)
    if not resume:
        fresh_folder(out)
    elif not (out/'manifest.json').exists():
        raise ValueError('--resume requires an existing manifest.json')
    lock = out/'.writer.lock'
    try:
        fd = lock.open('x')
    except FileExistsError as exc:
        raise ValueError('Dataset lock exists; another writer may be running. See README recovery instructions.') from exc
    signature = _signature(cfg, seed, 'dataset' if solve else 'place', save_highres, full_fields)
    try:
        with fd:
            import os
            fd.write(str(os.getpid()))
        if resume:
            manifest = json.loads((out/'manifest.json').read_text())
            if manifest['recipe_sha256'] != signature:
                raise ValueError('Configuration, seed, software version or export flags differ from existing dataset')
        else:
            manifest = {'schema_version': 1, 'software_version': __version__, 'recipe_sha256': signature,
                        'config': cfg, 'seed': seed, 'mode': 'dataset' if solve else 'place', 'samples': []}
        manifest.update(status='running', requested_count=count)
        atomic_json(out/'manifest.json', manifest)
        completed = {s['sample_index']: s for s in manifest['samples']}
        for index in range(count):
            final = out/f'sample_{index:06d}'
            if final.exists():
                info = json.loads((final/'sample.json').read_text())
                meta = json.loads((final/'metadata.json').read_text())
                required = ['target.npz', 'config_used.json']+(['measurements.npz', 'normalized.npz'] if solve else [])
                if info.get('sample_index') != index or info.get('recipe_sha256') != signature or meta['status'] != 'complete' or not all((final/f).is_file() for f in required):
                    raise ValueError(f'Existing sample is incomplete or belongs to another recipe: {final}')
                if index not in completed:
                    manifest['samples'].append(info)
                    completed[index] = info
                continue
            if index in completed:
                raise ValueError(f'Manifest refers to missing sample: {final}')
            scene, info = sample_scene(cfg, seed, index)
            info.update(directory=final.name, recipe_sha256=signature)
            print(f'Sample {index+1}/{count}: {info["object_count"]} objects, {info["split"]}', flush=True)
            stage = out/f'.sample_{index:06d}.partial-{uuid4().hex[:8]}'
            if solve:
                run_scene(scene, stage, verbose, save_highres=save_highres, full_fields=full_fields, plots=True)
            else:
                stage.mkdir()
                json_write(stage/'config_used.json', scene)
                labels = save_labels(stage, scene, save_highres)
                preview_plot(stage, scene, labels)
                json_write(stage/'metadata.json', {'status': 'complete', 'mode': 'geometry_only'})
            json_write(stage/'sample.json', info)
            stage.rename(final)
            manifest['samples'].append(info)
            atomic_json(out/'manifest.json', manifest)
        manifest.update(status='complete', completed_count=len(manifest['samples']))
        manifest.pop('error', None)
        atomic_json(out/'manifest.json', manifest)
        return manifest
    except BaseException as exc:
        if 'manifest' in locals() and manifest.get('recipe_sha256') == signature:
            manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            atomic_json(out/'manifest.json', manifest)
        raise
    finally:
        lock.unlink(missing_ok=True)
