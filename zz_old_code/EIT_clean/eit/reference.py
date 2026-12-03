"""Reference statistics and additional normalized data; no hardware dependencies."""
from pathlib import Path
import json
import numpy as np


def _ap(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (16, 16, 2) or not np.isfinite(value).all():
        raise ValueError('Expected finite 16 x 16 x 2 amplitude/phase array')
    if np.any(value[:, :, 0] < 0):
        raise ValueError('Amplitudes must be nonnegative')
    return value


def valid_channels(reference, min_amplitude_v=1e-6):
    """Exclude the grounded diagonal and near-zero reference amplitudes."""
    if not np.isfinite(min_amplitude_v) or min_amplitude_v <= 0:
        raise ValueError('min_amplitude_v must be finite and > 0')
    valid = _ap(reference)[:, :, 0] > min_amplitude_v
    np.fill_diagonal(valid, False)
    return valid


def reference_statistics(arrays, min_amplitude_v=1e-6):
    if len(arrays) < 2:
        raise ValueError('At least two successful references are required')
    samples = np.stack([_ap(a) for a in arrays])
    mean = np.empty((16, 16, 2))
    mean[:, :, 0] = samples[:, :, :, 0].mean(axis=0)
    resultant = np.exp(1j*samples[:, :, :, 1]).mean(axis=0)
    mean[:, :, 1] = np.angle(resultant)
    # The phase of a zero-amplitude ground electrode is physically undefined.
    # Keep finite AP values for compatibility, but flag these channels as invalid.
    valid = valid_channels(mean, min_amplitude_v)
    amplitude_std = samples[:, :, :, 0].std(axis=0, ddof=1)
    cv = np.full((16, 16), np.nan)
    np.divide(amplitude_std, mean[:, :, 0], out=cv, where=valid)
    phase_deviation = np.angle(np.exp(1j*(samples[:, :, :, 1]-mean[None, :, :, 1])))
    # RMS wrapped angular deviation with N-1 denominator, not a linear phase SD.
    phase_spread = np.sqrt(np.sum(phase_deviation**2, axis=0)/(len(samples)-1))
    phase_spread[~valid] = np.nan
    return {'mean_ap': mean, 'samples_ap': samples,
            'amplitude_std_v': amplitude_std,
            'amplitude_sem_v': amplitude_std/np.sqrt(len(samples)),
            'amplitude_cv': cv, 'phase_wrapped_spread_rad': phase_spread,
            'phase_resultant_length': np.abs(resultant), 'valid_mask': valid}


def build_reference(paths, folder, entries, *, min_amplitude_v=1e-6):
    """Average successful references equally and retain every individual input."""
    from .evaluation import plot_ap
    paths = [Path(p) for p in paths]
    if len(paths) != len(entries) or any(e['status'] != 'complete' for e in entries):
        raise ValueError('Reference series incomplete; no mean will be generated')
    stats = reference_statistics([np.load(p, allow_pickle=False) for p in paths], min_amplitude_v)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'REF_mean_AP.npy'
    np.save(path, stats['mean_ap'])
    np.savez_compressed(folder/'REF_statistics.npz', **stats)
    np.savetxt(folder/'REF_mean_amplitude_peak_v.csv', stats['mean_ap'][:, :, 0], delimiter=',')
    np.savetxt(folder/'REF_mean_phase_relative_rad.csv', stats['mean_ap'][:, :, 1], delimiter=',')
    plot_ap(stats['mean_ap'], folder/'REF_mean_Voltage_Phase.png')
    temperatures = []
    humidities = []
    for entry in entries:
        environment = entry.get('environment') or {}
        if environment.get('status') != 'ok':
            continue
        for key, target in [('temperature_c', temperatures),
                            ('relative_humidity_percent', humidities)]:
            value = environment.get(key)
            if isinstance(value, (int, float)) and np.isfinite(value):
                target.append(float(value))

    def summary(values):
        if not values:
            return {'count': 0, 'mean': None, 'min': None, 'max': None}
        return {'count': len(values), 'mean': float(np.mean(values)),
                'min': min(values), 'max': max(values)}

    valid = stats['valid_mask']
    cv = stats['amplitude_cv'][valid]
    data = {
        'count': len(paths),
        'mean_ap': path.name, 'statistics': 'REF_statistics.npz',
        'inputs': [str(p.relative_to(folder)) for p in paths],
        'scans': entries,
        'axis_order': ['ground_electrode', 'voltage_electrode', 'amplitude_phase'],
        'amplitude_unit': 'V_peak', 'phase_unit': 'rad_relative_to_injection_electrode',
        'averaging': 'arithmetic amplitudes; unweighted circular phases; equal scan weights',
        'standard_error_note': 'SEM assumes independent samples; drift/systematic errors are not removed',
        'min_amplitude_v': min_amplitude_v,
        'median_amplitude_cv': float(np.median(cv)) if len(cv) else None,
        'max_amplitude_cv': float(np.max(cv)) if len(cv) else None,
        'electrolyte_temperature_c': summary(temperatures),
        'temperature_source': 'nearby environment sensor, used as electrolyte temperature by agreement',
        'relative_humidity_percent': summary(humidities),
        'path_base_for_scans': 'session root; inputs are relative to Reference/',
        'automatic_outlier_rejection': False,
    }
    (folder/'reference.json').write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    return path


def save_normalized(measurement, reference, path, *, min_amplitude_v=1e-6):
    """Save A/A0-1 and wrapped phase differences separately from legacy AP files.

    Invalid channels are NaN and MUST be excluded using the corresponding mask.
    These arrays are not inputs for the archived reconstruction network.
    """
    measurement, reference = _ap(measurement), _ap(reference)
    valid = valid_channels(reference, min_amplitude_v)
    ratio = np.full((16, 16), np.nan)
    np.divide(measurement[:, :, 0], reference[:, :, 0], out=ratio, where=valid)
    phase_valid = valid & (measurement[:, :, 0] > min_amplitude_v)
    phase_delta = np.angle(np.exp(1j*(measurement[:, :, 1]-reference[:, :, 1])))
    phase_delta[~phase_valid] = np.nan
    np.savez_compressed(path, amplitude_relative=ratio-1,
                        phase_difference_rad=phase_delta,
                        valid_mask=valid, phase_valid_mask=phase_valid)
    return Path(path)
