#!/usr/bin/env python3
"""Long-term EIT stability evaluation from *_AP.npy files.

AP files contain absolute peak voltage amplitudes in volts in [:,:,0] and
phase relative to the injection electrode in radians in [:,:,1]. The script
normalizes each excitation row by its measured injection-electrode amplitude
(j=i+1), averages the first N homogeneous reference scans as a fixed baseline,
computes phase differences internally in degrees, and writes phase plots in radians.
"""
from __future__ import annotations
import argparse, json, re, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

# CRC Handbook data reproduced in the Colorado State University reference
# table: 0.3 wt% NaCl has kappa=5690 uS/cm at 25 C. Approximate temperature
# coefficient near room temperature (dilute NaCl): 2.05 %/K (Jenway data).
KAPPA_25_S_M = 0.569
ALPHA_PER_K = 0.0205


def file_index(p: Path) -> int:
    m = re.search(r'_(\d+)_AP\.npy$', p.name)
    return int(m.group(1)) if m else 0


def load_stack(folder: Path, pattern: str):
    files = sorted(folder.rglob(pattern), key=file_index)
    if not files:
        return [], None
    data = np.stack([np.load(f) for f in files])
    if data.ndim != 4 or data.shape[-1] < 2 or data.shape[1] != data.shape[2]:
        raise ValueError(f'Expected (n,n_electrodes,n_electrodes,2) arrays, got {data.shape}')
    return files, data


def circ_mean_deg(x, axis=0):
    r = np.deg2rad(x)
    return np.rad2deg(np.arctan2(np.nanmean(np.sin(r), axis=axis), np.nanmean(np.cos(r), axis=axis)))


def circ_diff_deg(x, ref):
    # Input in radians, output internally in degrees, wrapped to (-180,180].
    d = np.rad2deg(x - ref)
    return (d + 180.0) % 360.0 - 180.0


def env_meta(session_path: Path | None):
    if not session_path:
        return {}, {}
    obj = json.loads(session_path.read_text(encoding='utf-8'))
    temps, times = {}, {}
    for rec in obj.get('scans', []):
        i = rec.get('index'); env = rec.get('environment') or {}
        if i is not None and env.get('temperature_c') is not None:
            temps[int(i)] = float(env['temperature_c'])
        if i is not None:
            times[int(i)] = rec.get('started') or env.get('timestamp')
    return temps, times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='Extracted measurement folder, or folder containing reference and evaluation subfolders')
    p.add_argument('--references', type=Path, help='Folder with homogeneous *_AP.npy reference scans (required for final analysis)')
    p.add_argument('--measurements', type=Path, help='Folder with subsequent *_AP.npy measurement scans; default: INPUT/Evaluation or INPUT')
    p.add_argument('--session', type=Path, help='session.json with per-scan timestamps and temperatures; auto-detected if present')
    p.add_argument('--baseline-count', type=int, default=20, help='Number of first reference scans in fixed baseline (default: 20)')
    p.add_argument('--output', type=Path, help='Output folder (default: INPUT/stability)')
    p.add_argument('--allow-first-n-as-baseline', action='store_true', help='DEMO ONLY: use first N measurement scans as baseline when references are absent')
    p.add_argument('--water-mass-g', type=float, default=500.0)
    p.add_argument('--nacl-mass-g', type=float, default=1.500)
    p.add_argument('--temperature-uncertainty-k', type=float, default=0.0, help='Optional temperature sensor uncertainty for conductivity range')
    args = p.parse_args()
    if args.baseline_count < 2:
        p.error('--baseline-count must be at least 2')
    session = args.session or next(iter(args.input.rglob('session.json')), None)
    temps, times = env_meta(session)
    ref_dir = args.references
    meas_dir = args.measurements or (args.input / 'Evaluation' if (args.input / 'Evaluation').is_dir() else args.input)
    ref_files, refs = load_stack(ref_dir, '*_AP.npy') if ref_dir else ([], None)
    meas_files, meas = load_stack(meas_dir, 'EIT_*_AP.npy')
    if not meas_files:
        # Allows a reference-like naming convention for future runs if separated by directory.
        meas_files, meas = load_stack(meas_dir, '*_AP.npy')
    if refs is None:
        if not args.allow_first_n_as_baseline:
            raise SystemExit('No separate reference scans found. Provide --references. For a clearly labelled demonstration only, use --allow-first-n-as-baseline.')
        warnings.warn('DEMO: first measurement scans are being used as baseline; these are not homogeneous reference scans.')
        refs, meas = meas[:args.baseline_count], meas[args.baseline_count:]
        ref_files, meas_files = meas_files[:args.baseline_count], meas_files[args.baseline_count:]
    if len(ref_files) < args.baseline_count:
        raise SystemExit(f'Need {args.baseline_count} reference scans; found {len(ref_files)}')
    if meas is None or len(meas_files) == 0:
        raise SystemExit('No subsequent EIT measurement scans found.')
    refs = refs[:args.baseline_count]
    if meas.shape[1:] != refs.shape[1:]:
        raise SystemExit('Reference and measurement AP dimensions differ.')
    ne = refs.shape[1]
    ii, jj = np.indices((ne, ne))
    channel_mask = (jj != ii) & (jj != (ii + 1) % ne)
    # AP amplitudes are absolute volts. Normalize each scan and excitation
    # configuration by the voltage at its injection electrode (j=i+1).
    drive_j = (np.arange(ne) + 1) % ne
    def normalized_amplitude(stack):
        drive = stack[:, np.arange(ne), drive_j, 0]
        if np.any(~np.isfinite(drive)) or np.any(drive <= 0):
            raise SystemExit('Invalid or nonpositive injection-electrode amplitude in AP data.')
        return stack[..., 0] / drive[:, :, None]
    refs_amp_norm = normalized_amplitude(refs)
    meas_amp_norm = normalized_amplitude(meas)
    # Per-channel baseline: arithmetic mean of normalized amplitudes; circular mean of phase.
    baseline_amp = np.nanmean(refs_amp_norm, axis=0)
    baseline_phase_deg = circ_mean_deg(np.rad2deg(refs[..., 1]), axis=0)
    da = meas_amp_norm - baseline_amp
    dp_deg = circ_diff_deg(meas[..., 1], np.deg2rad(baseline_phase_deg))
    # Outlier diagnostic over each homogeneous reference scan, against the baseline.
    ref_da = refs_amp_norm - baseline_amp
    ref_dp = circ_diff_deg(refs[..., 1], np.deg2rad(baseline_phase_deg))
    ref_rms_amp = np.sqrt(np.nanmean(np.where(channel_mask, ref_da**2, np.nan), axis=(1,2)))
    ref_rms_phase_deg = np.sqrt(np.nanmean(np.where(channel_mask, ref_dp**2, np.nan), axis=(1,2)))
    def robust_flags(v):
        center = np.nanmedian(v); mad = np.nanmedian(np.abs(v-center))
        threshold = center + 3 * 1.4826 * mad if mad > 0 else center + max(1e-12, abs(center)*0.1)
        return v > threshold
    # A baseline scan is flagged if either amplitude or phase deviates robustly.
    outlier_flags = robust_flags(ref_rms_amp) | robust_flags(ref_rms_phase_deg)
    rms_amp = np.sqrt(np.nanmean(np.where(channel_mask, da**2, np.nan), axis=(1,2)))
    max_amp = np.nanmax(np.where(channel_mask, np.abs(da), np.nan), axis=(1,2))
    rms_phase_deg = np.sqrt(np.nanmean(np.where(channel_mask, dp_deg**2, np.nan), axis=(1,2)))
    max_phase_deg = np.nanmax(np.where(channel_mask, np.abs(dp_deg), np.nan), axis=(1,2))
    # Convert the mass recipe to mass fraction; use close 0.3 wt% NaCl reference
    # value and first-order temperature compensation around 25 C.
    mass_fraction_pct = 100 * args.nacl_mass_g / (args.nacl_mass_g + args.water_mass_g)
    kappa_25 = KAPPA_25_S_M * mass_fraction_pct / 0.3
    temp_values = np.array([temps.get(file_index(f), np.nan) for f in meas_files])
    kappa = kappa_25 * (1 + ALPHA_PER_K * (temp_values - 25))
    kappa_lo = kappa_25 * (1 + ALPHA_PER_K * (temp_values - args.temperature_uncertainty_k - 25))
    kappa_hi = kappa_25 * (1 + ALPHA_PER_K * (temp_values + args.temperature_uncertainty_k - 25))
    out = args.output or args.input / 'stability'; out.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(meas_files))
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    ax[0].plot(x, rms_amp, label=r'$D_U$ (RMS)'); ax[0].plot(x, max_amp, label=r'$D_U^{\max}$')
    ax[0].set_ylabel('Normalized amplitude deviation\n(dimensionless)'); ax[0].grid(alpha=.3); ax[0].legend()
    # Paper representation in radians, while calculations and CSV metrics use degrees.
    ax[1].plot(x, np.deg2rad(rms_phase_deg), label=r'$D_\phi$ (RMS)')
    ax[1].plot(x, np.deg2rad(max_phase_deg), label=r'$D_\phi^{\max}$')
    ax[1].set_ylabel('Phase deviation (rad)'); ax[1].grid(alpha=.3); ax[1].legend()
    if np.isfinite(temp_values).any():
        ax[2].plot(x, temp_values, color='tab:green', label='Temperature')
        ax[2].set_ylabel('Temperature (°C)'); ax[2].legend(loc='upper left')
    ax[2].set_xlabel('Measurement index'); ax[2].grid(alpha=.3)
    if np.isfinite(kappa).any():
        axk = ax[2].twinx(); axk.plot(x, kappa, color='tab:blue', alpha=.65, label='Estimated conductivity')
        axk.set_ylabel('Estimated conductivity (S/m)')
        axk.legend(loc='upper right')
    fig.savefig(out / 'longterm_stability.png', dpi=220); plt.close(fig)
    csv = np.column_stack((x, rms_amp, max_amp, rms_phase_deg, max_phase_deg, temp_values, kappa, kappa_lo, kappa_hi))
    np.savetxt(out/'stability_metrics.csv', csv, delimiter=',', comments='', fmt='%.9g',
      header='measurement_index,rms_normalized_amplitude_deviation,max_abs_normalized_amplitude_deviation,rms_phase_deg,max_abs_phase_deg,temperature_c,estimated_conductivity_S_m,estimated_conductivity_low_S_m,estimated_conductivity_high_S_m')
    np.savetxt(out/'reference_quality.csv', np.column_stack((np.arange(len(ref_files)), ref_rms_amp, ref_rms_phase_deg, outlier_flags.astype(int))), delimiter=',', comments='', fmt=['%d','%.9g','%.9g','%d'], header='reference_index,rms_normalized_amplitude_deviation,rms_phase_deviation_deg,outlier_flag')
    finite_k = kappa[np.isfinite(kappa)]
    summary = {'reference_scans_used': args.baseline_count, 'reference_outlier_indices_flagged': np.flatnonzero(outlier_flags).tolist(),
      'measurement_scans': len(meas_files), 'valid_channel_count': int(channel_mask.sum()),
      'raw_AP_amplitude_unit': 'V_peak', 'amplitude_normalization': 'A[i,j] / A[i,(i+1) mod n] for each scan and excitation row',
      'phase_internal_unit': 'degree', 'phase_plot_unit': 'radian',
      'nacl_mass_g': args.nacl_mass_g, 'water_mass_g': args.water_mass_g, 'nacl_mass_fraction_percent': mass_fraction_pct,
      'conductivity_estimate_method': '0.3 wt% NaCl reference at 25 C (0.569 S/m), linearly scaled by mass fraction and temperature coefficient 2.05%/K; approximate literature estimate, not measured',
      'estimated_conductivity_min_S_m': float(np.nanmin(finite_k)) if finite_k.size else None,
      'estimated_conductivity_max_S_m': float(np.nanmax(finite_k)) if finite_k.size else None,
      'estimated_temperature_min_C': float(np.nanmin(temp_values)) if np.isfinite(temp_values).any() else None,
      'estimated_temperature_max_C': float(np.nanmax(temp_values)) if np.isfinite(temp_values).any() else None,
      'max_rms_amplitude_deviation': float(np.nanmax(rms_amp)), 'max_abs_amplitude_deviation': float(np.nanmax(max_amp)),
      'max_rms_phase_deviation_deg': float(np.nanmax(rms_phase_deg)), 'max_abs_phase_deviation_deg': float(np.nanmax(max_phase_deg))}
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2)); print(f'Wrote outputs to: {out}')

if __name__ == '__main__': main()
