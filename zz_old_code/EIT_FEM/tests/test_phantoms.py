from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
from eit_fem.config import load_config, validate_config
from eit_fem.phantoms import (sample_scene, validate_phantoms, rasterize, rotate_scene,
                              augment_measurements, normalize_measurements)
from eit_fem.mesh import generate_mesh, Mesh
from eit_fem.solver import CEMSystem, parameters, protocol_currents, measurement_arrays, diagnostics, tetra_geometry
from eit_fem.phantom_workflow import batch

ROOT = Path(__file__).resolve().parents[1]


def base():
    return load_config(ROOT/'configs/phantom_dataset.json')


def test_sampling_reproducibility_clearances_and_class_distribution():
    cfg = base()
    counts = []
    for index in range(100):
        scene, info = sample_scene(cfg, 927, index)
        again, again_info = sample_scene(cfg, 927, index)
        assert scene == again and info == again_info
        p, _, _ = validate_phantoms(scene)
        counts.append(len(p['objects']))
        assert all(.01 <= o['diameter_m'] <= .05 for o in p['objects'])
        assert info['split'] in ('train', 'validation', 'test')
    assert set(counts) == set(range(5))
    with pytest.raises(ValueError, match='nonnegative'):
        sample_scene(cfg, -1)


def test_impossible_packing_fails_instead_of_reducing_count():
    cfg = base()
    cfg['sampling'].update(count_weights=[0,0,0,0,1], diameter_min_m=.05, diameter_max_m=.05,
                           max_scene_attempts=3, max_position_attempts=20)
    with pytest.raises(ValueError, match='Could not place 4'):
        sample_scene(cfg, 2)


def test_geometry_checks_overlaps_wall_and_unknown_keys():
    cfg = load_config(ROOT/'configs/phantom_single.json')
    cfg['phantoms']['objects'][0]['center_m'] = [.06, 0]
    with pytest.raises(ValueError, match='wall'):
        validate_config(cfg)
    cfg['phantoms']['objects'][0]['center_m'] = [0, 0]
    cfg['phantoms']['objects'] *= 2
    with pytest.raises(ValueError, match='overlap'):
        validate_config(cfg)
    cfg = base(); cfg['images']['training_pixels'] = 127
    with pytest.raises(ValueError, match='multiple'):
        validate_config(cfg)
    cfg = base(); cfg['images']['pixels_typo'] = 128
    with pytest.raises(ValueError, match='Unknown'):
        validate_config(cfg)


def test_raster_area_orientation_rotation_and_empty_case():
    cfg = load_config(ROOT/'configs/phantom_single.json')
    labels = rasterize(cfg)
    assert labels['phantom_mask_high'].shape == (1024,1024)
    assert labels['phantom_fraction'].shape == (128,128)
    assert labels['phantom_fraction'].dtype == np.float32
    area = labels['phantom_mask_high'].sum()*labels['pixel_size_high_m']**2
    exact = np.pi*(.025/2)**2
    assert abs(area/exact-1) < .003
    y, x = np.nonzero(labels['phantom_mask_high'])
    assert x.mean() > 512 and y.mean() < 512
    unchanged = deepcopy(cfg)
    rotated = rasterize(rotate_scene(cfg, 4))
    assert cfg == unchanged
    np.testing.assert_array_equal(rotated['phantom_mask_high'], np.rot90(labels['phantom_mask_high']))
    full_turn = rasterize(rotate_scene(cfg, 16))
    np.testing.assert_array_equal(full_turn['phantom_mask_high'], labels['phantom_mask_high'])
    assert not np.any(rasterize(base())['phantom_mask_high'])
    # Block averaging preserves sampled physical area.
    assert labels['phantom_fraction'].sum()*labels['pixel_size_training_m']**2 == pytest.approx(area, rel=1e-7)


def test_rotation_axes_legacy_mask_and_asymmetric_contacts():
    cfg = base()
    a = np.arange(256).reshape(16,16)
    out = augment_measurements(cfg, {'a': a}, 1)['a']
    assert out[1,2] == a[0,1] and out[0,0] == a[15,15]
    assert out[1,0] == a[0,15]
    cfg['contact']['real_ohm_m2'] = [1e-3]*32
    cfg['contact']['real_ohm_m2'][1] = 2e-3
    with pytest.raises(ValueError, match='identical'):
        augment_measurements(cfg, {'a': a}, 1)


def test_normalization_masks_and_phase_wrap():
    amp = np.ones((16,16)); np.fill_diagonal(amp, 0)
    a = dict(amplitude_peak_v=amp.copy(), phase_relative_rad=np.full((16,16), np.deg2rad(-179)), phase_valid=amp>0)
    ref = dict(amplitude_peak_v=amp/2, phase_relative_rad=np.full((16,16), np.deg2rad(179)), phase_valid=amp>0)
    a['amplitude_peak_v'][0,2] = 0
    result = normalize_measurements(a, ref)
    assert np.isnan(result['amplitude_relative'].diagonal()).all()
    assert result['amplitude_relative'][0,1] == 1
    assert result['amplitude_relative'][0,2] == -1
    assert result['phase_difference_rad'][0,1] == pytest.approx(np.deg2rad(2))
    assert not result['phase_valid_mask'][0,2]


def test_place_resume_reproduces_geometry_and_preserves_split(tmp_path):
    cfg = base();cfg['images'] = {'reference_pixels':128, 'training_pixels':32, 'min_amplitude_v':1e-6}
    first = batch(cfg, tmp_path/'data', 2, seed=71, solve=False)
    before = (tmp_path/'data/sample_000000/config_used.json').read_bytes()
    second = batch(cfg, tmp_path/'data', 3, seed=71, solve=False, resume=True)
    assert before == (tmp_path/'data/sample_000000/config_used.json').read_bytes()
    assert first['samples'][0] == second['samples'][0]
    assert len(second['samples']) == 3
    assert not (tmp_path/'data/.writer.lock').exists()
    changed = deepcopy(cfg);changed['sampling']['diameter_min_m'] = .015
    with pytest.raises(ValueError, match='differ'):
        batch(changed, tmp_path/'data', 3, seed=71, solve=False, resume=True)
    for entry in second['samples']:
        expected, info = sample_scene(cfg, 71, entry['sample_index'])
        actual = json.loads((tmp_path/'data'/entry['directory']/'config_used.json').read_text())
        assert actual == expected and entry['split'] == info['split']


def test_resume_after_failed_sample_retains_diagnostics(tmp_path, monkeypatch):
    import eit_fem.phantom_workflow as workflow
    cfg = base();cfg['images']['reference_pixels'] = 128
    original = workflow.preview_plot
    calls = [0]
    def fail_second(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2: raise RuntimeError('simulated interruption')
        return original(*args, **kwargs)
    monkeypatch.setattr(workflow, 'preview_plot', fail_second)
    with pytest.raises(RuntimeError, match='interruption'):
        batch(cfg, tmp_path/'data', 3, seed=71, solve=False)
    meta = json.loads((tmp_path/'data/manifest.json').read_text())
    assert meta['status'] == 'failed' and len(meta['samples']) == 1
    assert list((tmp_path/'data').glob('.sample_*.partial-*'))
    monkeypatch.setattr(workflow, 'preview_plot', original)
    meta = batch(cfg, tmp_path/'data', 3, seed=71, solve=False, resume=True)
    assert meta['status'] == 'complete' and len(meta['samples']) == 3


@pytest.fixture(scope='module')
def phantom_mesh():
    cfg = load_config(ROOT/'configs/phantom_single.json')
    cfg['mesh'].update(bulk_size_m=.010, electrode_size_m=.0015, electrode_edge_size_m=.0006, phantom_size_m=.003)
    cfg['physics']['fem_order'] = 1
    mesh = generate_mesh(cfg)
    return cfg, mesh


def test_material_mesh_volume_and_roundtrip(phantom_mesh, tmp_path):
    cfg, mesh = phantom_mesh
    volumes, _ = tetra_geometry(mesh)
    expected = np.pi*(.025/2)**2*.020
    assert set(mesh.material_ids) == {0,1}
    assert abs(volumes[mesh.material_ids==1].sum()/expected-1) < .02
    mesh.save(tmp_path/'mesh.npz')
    np.testing.assert_array_equal(Mesh.load(tmp_path/'mesh.npz').material_ids, mesh.material_ids)


def test_phantom_forward_limit_and_insulator_saturation(phantom_mesh):
    cfg, mesh = phantom_mesh
    background, z = parameters(cfg)
    result = []
    for ratio in [1.,1e-3,1e-5]:
        gamma = np.where(mesh.material_ids > 0, background*ratio, background)
        system = CEMSystem(mesh, gamma, z, order=1)
        sol = system.solve(protocol_currents(cfg))
        data = measurement_arrays(sol, cfg)
        diag = diagnostics(system, sol, data, cfg)
        assert diag['consistency_passed']
        assert diag['rotational_symmetry_relative_error'] is None if ratio != 1 else diag['rotational_symmetry_relative_error'] is not None
        result.append(data)
    normalized = normalize_measurements(result[2], result[0])
    assert np.nanmax(np.abs(normalized['amplitude_relative'])) > .005
    relative_change = np.linalg.norm(result[2]['voltage_complex_v']-result[1]['voltage_complex_v'])/np.linalg.norm(result[2]['voltage_complex_v'])
    assert relative_change < .001
    zeros = normalize_measurements(result[0], result[0])
    np.testing.assert_array_equal(zeros['amplitude_relative'][zeros['valid_mask']], 0)
