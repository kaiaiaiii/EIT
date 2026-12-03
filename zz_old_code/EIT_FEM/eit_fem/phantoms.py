"""Circular full-height phantoms, bounded rejection sampling and geometric labels."""
from copy import deepcopy
import math
import numpy as np

PHANTOM_DEFAULTS = dict(objects=[], conductivity_ratio=1e-5, relative_permittivity=3.0,
                        wall_clearance_m=.003, object_clearance_m=.004)
IMAGE_DEFAULTS = dict(reference_pixels=1024, training_pixels=128, min_amplitude_v=1e-6)
SAMPLING_DEFAULTS = dict(count_weights=[.08, .23, .23, .23, .23], diameter_min_m=.010,
                         diameter_max_m=.050, max_scene_attempts=500,
                         max_position_attempts=1000, split_fractions=[.8, .1, .1])


def _section(cfg, name, defaults):
    result = deepcopy(defaults)
    supplied = cfg.get(name, {})
    if not isinstance(supplied, dict) or set(supplied)-set(defaults)-{'note'}:
        raise ValueError(f'Unknown keys or invalid object in {name}')
    result.update(deepcopy(supplied))
    return result


def settings(cfg):
    return (_section(cfg, 'phantoms', PHANTOM_DEFAULTS),
            _section(cfg, 'images', IMAGE_DEFAULTS),
            _section(cfg, 'sampling', SAMPLING_DEFAULTS))


def _positive(value, name, zero=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if value < 0 or (value == 0 and not zero):
        raise ValueError(f'{name} must be positive' + (' or zero' if zero else ''))


def validate_phantoms(cfg):
    p, im, s = settings(cfg)
    for key in ('conductivity_ratio', 'relative_permittivity', 'wall_clearance_m', 'object_clearance_m'):
        _positive(p[key], key, zero=key != 'conductivity_ratio')
    if p['conductivity_ratio'] > 1:
        raise ValueError('This phantom generator supports resistive/insulating inclusions: ratio <= 1')
    for key in ('reference_pixels', 'training_pixels'):
        if type(im[key]) is not int or im[key] < 8:
            raise ValueError(f'{key} must be an integer >= 8')
    if im['reference_pixels'] % im['training_pixels']:
        raise ValueError('reference_pixels must be an integer multiple of training_pixels')
    _positive(im['min_amplitude_v'], 'min_amplitude_v')
    radius = cfg['geometry']['diameter_m']/2
    if not isinstance(p['objects'], list) or len(p['objects']) > 4:
        raise ValueError('phantoms.objects must be a list with 0..4 objects')
    for i, obj in enumerate(p['objects']):
        if not isinstance(obj, dict) or set(obj) != {'shape', 'center_m', 'diameter_m'}:
            raise ValueError('Each phantom needs exactly shape, center_m and diameter_m')
        if obj['shape'] != 'circle':
            raise ValueError('Only circle (full-height cylinder) is supported in v0.2')
        center = obj['center_m']
        if not isinstance(center, list) or len(center) != 2:
            raise ValueError('center_m must contain x,y in metres')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in center):
            raise ValueError('center_m must be finite')
        _positive(obj['diameter_m'], 'diameter_m')
        r = obj['diameter_m']/2
        if np.linalg.norm(center)+r+p['wall_clearance_m'] > radius+1e-12:
            raise ValueError(f'Phantom {i} violates wall clearance')
        for other in p['objects'][:i]:
            if np.linalg.norm(np.subtract(center, other['center_m'])) < r+other['diameter_m']/2+p['object_clearance_m']-1e-12:
                raise ValueError(f'Phantom {i} overlaps another phantom or violates clearance')
    for key in ('diameter_min_m', 'diameter_max_m'):
        _positive(s[key], key)
    if s['diameter_max_m'] < s['diameter_min_m']:
        raise ValueError('diameter_max_m must be >= diameter_min_m')
    for key in ('max_scene_attempts', 'max_position_attempts'):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key, length in [('count_weights', 5), ('split_fractions', 3)]:
        v = s[key]
        if not isinstance(v, list) or len(v) != length:
            raise ValueError(f'{key} must contain {length} entries')
        for x in v:
            _positive(x, key, zero=True)
        if sum(v) <= 0:
            raise ValueError(f'{key} must have positive sum')
    return p, im, s


def sample_scene(cfg, seed, index=0):
    """Fix object count first; retry sizes/positions without silently reducing it.

    Uniform diameter and area-uniform centre PROPOSALS, conditioned on packing.
    Rejection and largest-first placement bias the accepted joint distribution.
    """
    p, _, s = validate_phantoms(cfg)
    if type(seed) is not int or seed < 0 or type(index) is not int or index < 0:
        raise ValueError('seed and index must be nonnegative integers')
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    count = int(rng.choice(5, p=np.array(s['count_weights'])/sum(s['count_weights'])))
    radius = cfg['geometry']['diameter_m']/2
    objects = []
    for attempt in range(1, s['max_scene_attempts']+1):
        diameters = np.sort(rng.uniform(s['diameter_min_m'], s['diameter_max_m'], count))[::-1]
        objects = []
        for diameter in diameters:
            available = radius-p['wall_clearance_m']-diameter/2
            if available < 0: break
            for _ in range(s['max_position_attempts']):
                rho = available*np.sqrt(rng.random())
                angle = rng.uniform(0, 2*np.pi)
                center = rho*np.array([np.cos(angle), np.sin(angle)])
                if all(np.linalg.norm(center-o['center_m']) >= (diameter+o['diameter_m'])/2+p['object_clearance_m'] for o in objects):
                    objects.append(dict(shape='circle', center_m=center.tolist(), diameter_m=float(diameter)))
                    break
            else:
                break
        if len(objects) == count:
            break
    else:
        raise ValueError(f'Could not place {count} phantoms after {s["max_scene_attempts"]} attempts; relax size/clearance constraints')
    result = deepcopy(cfg)
    p['objects'] = objects
    result['phantoms'] = p
    validate_phantoms(result)
    split_rng = np.random.default_rng(np.random.SeedSequence([seed, index, 0x53504c49]))
    split = str(split_rng.choice(['train', 'validation', 'test'], p=np.array(s['split_fractions'])/sum(s['split_fractions'])))
    return result, {'seed': seed, 'sample_index': index, 'base_geometry_id': f'{seed}:{index}',
                    'split': split, 'placement_attempts': attempt, 'object_count': count,
                    'area_fraction_exact': float(sum(o['diameter_m']**2 for o in objects)/cfg['geometry']['diameter_m']**2)}


def rotate_scene(cfg, steps):
    """Positive steps follow increasing active-electrode numbering."""
    if type(steps) is not int:
        raise ValueError('steps must be an integer')
    result = deepcopy(cfg)
    active = cfg['protocol']['active_physical_electrodes']
    sign = 1 if cfg['geometry']['numbering'] == 'counterclockwise' else -1
    theta = sign*2*np.pi*(steps % len(active))/len(active)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    p, _, _ = settings(cfg)
    for obj in p['objects']:
        obj['center_m'] = (rot@obj['center_m']).tolist()
    result['phantoms'] = p
    validate_phantoms(result)
    return result


def rasterize(cfg):
    """Pixel-centre raster at high resolution; area averaging for training.

    Image rows run from +y to -y, columns from -x to +x. Low-resolution
    fractions are approximations from fine sampling, not exact CAD integrals.
    """
    p, im, _ = validate_phantoms(cfg)
    n, low = im['reference_pixels'], im['training_pixels']
    radius = cfg['geometry']['diameter_m']/2
    x = ((np.arange(n)+.5)/n*2-1)*radius
    y = -x
    xx, yy = x[None, :], y[:, None]
    dish = (xx*xx+yy*yy) <= radius*radius
    phantom = np.zeros((n, n), dtype=bool)
    for obj in p['objects']:
        cx, cy = obj['center_m']
        phantom |= (xx-cx)**2+(yy-cy)**2 <= (obj['diameter_m']/2)**2
    phantom &= dish
    factor = n//low
    def reduce(a):
        return a.reshape(low, factor, low, factor).mean(axis=(1, 3), dtype=np.float64).astype(np.float32)
    return {'phantom_mask_high': phantom.astype(np.uint8), 'dish_mask_high': dish.astype(np.uint8),
            'phantom_fraction': reduce(phantom), 'dish_fraction': reduce(dish),
            'pixel_size_high_m': 2*radius/n, 'pixel_size_training_m': 2*radius/low}


def normalize_measurements(data, reference, min_amplitude_v=1e-6):
    a, a0 = data['amplitude_peak_v'], reference['amplitude_peak_v']
    valid = a0 > min_amplitude_v
    np.fill_diagonal(valid, False)
    x = np.full_like(a, np.nan)
    np.divide(a, a0, out=x, where=valid)
    phase_valid = valid & data['phase_valid'] & reference['phase_valid'] & (a > min_amplitude_v)
    phase = np.angle(np.exp(1j*(data['phase_relative_rad']-reference['phase_relative_rad'])))
    phase[~phase_valid] = np.nan
    return {'amplitude_relative': x-1, 'phase_difference_rad': phase,
            'valid_mask': valid, 'phase_valid_mask': phase_valid}


def augment_measurements(cfg, arrays, steps):
    """Rotate full measurement matrices; guard physical symmetry assumptions.

    Pass only matrices with leading axes (ground, voltage), e.g. contents of
    normalized.npz or AP array in a dict. Never split rotations across subsets.
    Raster labels must be regenerated with rasterize(rotate_scene(cfg, steps)).
    """
    if type(steps) is not int:
        raise ValueError('steps must be an integer')
    n = cfg['geometry']['electrode_count']
    active = np.array(cfg['protocol']['active_physical_electrodes'])
    gaps = np.diff(np.r_[active, active[0]+n]) % n
    for key in ['real_ohm_m2', 'imag_ohm_m2']:
        z = np.asarray(cfg['contact'][key])
        if not np.allclose(z, z.flat[0], rtol=1e-12, atol=0):
            raise ValueError('Rotation augmentation requires identical electrode contacts')
    if not np.all(gaps == gaps[0]) or np.sum(gaps) != n:
        raise ValueError('Rotation augmentation requires uniformly ordered active electrodes')
    m = len(active)
    result = {}
    for key, value in arrays.items():
        value = np.asarray(value)
        if value.shape[:2] != (m, m):
            raise ValueError(f'{key}: expected leading axes ({m},{m})')
        result[key] = np.roll(value, shift=(int(steps), int(steps)), axis=(0, 1))
    return result
