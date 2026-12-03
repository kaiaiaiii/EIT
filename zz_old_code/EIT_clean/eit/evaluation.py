"""Saleae CSV -> [ground electrode, voltage electrode, amplitude/phase].

Preserves the final-2023 amplitude/phase convention. No adjacent-voltage
subtraction is applied: Ayman's archived wrapper consumes these amplitudes.
"""
from pathlib import Path
import json
import re
import numpy as np
import warnings


def format_warning(message, category, filename, lineno, line=None):
    return f"{filename}:{lineno}: {category.__name__}: {message}\n"

warnings.formatwarning = format_warning

def read_csv(path, channel_order=None):
    """Accept numeric CSV or one/two text header lines; reject malformed data."""
    path = Path(path)
    with path.open(encoding='utf-8-sig') as stream:
        skip = 0
        for line in stream:
            try:
                values = [float(v) for v in line.strip().split(',')]
                if len(values) == 17:
                    break
            except ValueError:
                pass
            skip += 1
            if skip > 10:
                raise ValueError('Expected time + 16 analog channels; check Saleae export settings.')
        else:
            raise ValueError('CSV contains no data.')
    data = np.loadtxt(path, delimiter=',', skiprows=skip, ndmin=2)
    if data.shape[1] != 17 or data.shape[0] < 10 or not np.isfinite(data).all():
        raise ValueError('Expected finite N x 17 array (time in s, 16 voltages in V).')
    if channel_order is not None:
        if sorted(channel_order) != list(range(16)):
            raise ValueError('channel_order must be a permutation of 0..15.')
        data = data[:, [0] + [i+1 for i in channel_order]]
    return data


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def evaluate_array(data, excitation=5000, threshold=0.05, transient_s=0.075):
    """Find one sustained ground interval per channel and extract its harmonics.

    The old 75 ms moving-window erosion is implemented as run-length trimming.
    Multiple active ground intervals trigger a warning; the first is selected
    as in the experimental acquisition version. Idle intervals with no measurable excitation are excluded.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] != 17 or len(data) < 10 or not np.isfinite(data).all():
        raise ValueError('Expected finite N x 17 data.')
    dt = np.diff(data[:, 0])
    if np.any(dt <= 0):
        raise ValueError('Time stamps must increase strictly.')
    rate = 1 / np.median(dt)
    if not np.allclose(dt, 1/rate, rtol=0.02, atol=1e-9):
        raise ValueError('Nonuniform samples or gaps; export one row per analog sample.')
    if not (0 < excitation < rate/2) or threshold <= 0 or transient_s <= 0:
        raise ValueError('Invalid frequency, threshold or transient duration.')
    guard = int(round(rate * transient_s / 2))
    voltages = data[:, 1:]
    from scipy.ndimage import maximum_filter1d
    # Exclude no-current pre/post phases before finding ground runs. Otherwise
    # electrode 0/15 can merge with idle time and their midpoint lands in silence.
    envelope = maximum_filter1d(np.max(np.abs(voltages),axis=1),
                                size=max(1,int(np.ceil(rate/excitation))),mode='constant')
    active = envelope > threshold
    intervals = []
    candidate_counts = []
    for electrode in range(16):
        candidates = []
        for start, end in _runs((np.abs(voltages[:, electrode]) <= threshold) & active):
            a, b = start + guard, end - guard
            if b-a < max(4, int(np.ceil(2*rate/excitation))):
                continue
            rms = np.sqrt(np.mean(voltages[a:b]**2, axis=0))
            if np.max(rms) > threshold:
                candidates.append((a, b))
        if len(candidates) == 0:
            raise ValueError(f'Electrode {electrode}: {len(candidates)} usable ground intervals; '
                             'check wiring, capture duration, threshold and transient_s.')
        if len(candidates) > 1:
            print (candidates)
            #raise ValueError(f'Electrode {electrode}: {len(candidates)} usable ground intervals; '
            #                 'check wiring, capture duration, threshold and transient_s.')
            warnings.warn(f'Electrode {electrode}: {len(candidates)} usable ground intervals; '
                             'evaluating first intervall.')
                             
        candidate_counts.append(len(candidates))
        intervals.append(candidates[0])
    if any(intervals[i][1] > intervals[i+1][0] for i in range(15)):
        raise ValueError('Ground intervals overlap or have wrong order; verify channel_order and MUX mapping.')
    
    minimum = min(b-a for a, b in intervals)
    cycles = int(np.floor(minimum * excitation / rate))
    n = int(round(cycles * rate / excitation))
    if n < 4 or cycles < 2:
        raise ValueError('Ground intervals too short for harmonic extraction.')
    coherent = abs(n * excitation / rate - cycles) < 1e-5
    ap = np.empty((16, 16, 2))
    for i, (a, b) in enumerate(intervals):
        start = a + (b-a-n)//2
        block = voltages[start:start+n]
        if coherent:
            phasor = np.fft.rfft(block, axis=0)[cycles] * (2/n)
        else:
            # Exact-frequency sinusoid + DC fit if no coherent FFT window exists.
            omega_t = 2*np.pi*excitation*np.arange(n)/rate
            design = np.column_stack((np.cos(omega_t), np.sin(omega_t), np.ones(n)))
            coeff = np.linalg.lstsq(design, block, rcond=None)[0]
            phasor = coeff[0] - 1j*coeff[1]
        phase = np.angle(phasor)
        phase = (phase-phase[(i+1)%16]+np.pi) % (2*np.pi)-np.pi
        ap[i, :, 0], ap[i, :, 1] = np.abs(phasor), phase
    return ap, {'sample_rate_hz': float(rate), 'excitation_hz': excitation,
                'threshold_v': threshold, 'transient_s': transient_s,
                'samples_per_segment': n, 'method': 'fft' if coherent else 'sinusoid_fit',
                'ground_interval_candidate_counts': candidate_counts,
                'ground_intervals_samples': [[int(a),int(b)] for a,b in intervals]}


def evaluate(datafile, excitation=5000, debug=False, *, channel_order=None,
             threshold=0.05, transient_s=0.075, output_dir=None):
    path = Path(datafile)
    ap, metadata = evaluate_array(read_csv(path, channel_order), excitation, threshold, transient_s)
    folder = Path(output_dir) if output_dir else path.parent / 'Evaluation'
    folder.mkdir(parents=True, exist_ok=True)
    match = re.fullmatch(r'EIT_(\d+)', path.stem)
    stem = f'EIT_{int(match[1]):03d}' if match else path.stem
    result = folder / f'{stem}_AP.npy'
    np.save(result, ap)
    metadata['input'] = str(path.resolve())
    metadata['channel_order'] = channel_order or list(range(16))
    (folder / f'{stem}_evaluation.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    plot_ap(ap, folder / f'{stem}_Voltage_Phase.png')
    return result


def plot_ap(ap, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for axis, plane, label in zip(axes, (ap[:, :, 0], ap[:, :, 1]), ('Amplitude / V', 'Phase / rad')):
        im = axis.imshow(plane)
        #axis.set(xlabel='Voltage electrode', ylabel='Ground electrode', title=label)
        axis.set(
            xlabel='Voltage electrode',
            ylabel='Ground electrode',
            title=label
        )
        axis.set_xticks([3, 7, 11, 15], labels=['4', '8', '12', '16'])
        axis.set_yticks([3, 7, 11, 15], labels=['4', '8', '12', '16'])
        
        fig.colorbar(im, ax=axis)
    fig.savefig(path, dpi=160)
    plt.close(fig)
