#!/usr/bin/env python3
"""Long-term EIT stability evaluation from *_AP.npy files.

AP files contain absolute peak voltage amplitudes in volts in [:,:,0] and
phase relative to the injection electrode in radians in [:,:,1]. The script
normalizes each excitation row by its measured injection-electrode amplitude
(j=i+1), averages the first N homogeneous reference scans as a fixed baseline,
computes phase differences internally in degrees, and writes phase plots in radians.
"""
from __future__ import annotations
import argparse, csv, json, re, warnings
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import matplotlib.pyplot as plt

# Reference chart: 0.3 wt% NaCl has kappa=5690 uS/cm at 25 C. The
# approximate temperature coefficient used here is 2.12 %/K.
KAPPA_25_S_M = 0.569
ALPHA_PER_K = 0.0212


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


def scan_timestamp(value):
    """Parse acquisition timestamps without relying on file modification times."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    value = str(value).strip()
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        for fmt in ('%Y%m%d_%H%M%S', '%Y-%m-%d_%H-%M-%S', '%Y%m%d-%H%M%S'):
            try:
                dt = datetime.strptime(value, fmt)
                break
            except ValueError:
                dt = None
        if dt is None:
            return None
    # Naive timestamps from a single acquisition computer retain their order;
    # assign UTC so they can also be compared with timezone-aware timestamps.
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def find_session_metadata(folder: Path):
    paths = sorted(folder.rglob('session.json'))
    if not paths:
        return None
    if len(paths) > 1:
        # Prefer a metadata file at the session root; otherwise require one
        # unambiguous metadata file rather than guessing which scan log to use.
        root_file = folder / 'session.json'
        if root_file in paths:
            return root_file
        raise SystemExit(f'Multiple session.json files found in {folder}; please pass one with --session for this session.')
    return paths[0]


def find_data_subdir(folder: Path, kind: str):
    """Find a reference/evaluation folder, accepting common English/German names."""
    if kind == 'reference':
        words = ('reference', 'references', 'referenz', 'referenzen', 'ref')
    else:
        words = ('evaluation', 'measurements', 'measurement', 'messungen', 'messung', 'data')
    candidates = []
    for d in folder.rglob('*'):
        if not d.is_dir():
            continue
        name = d.name.casefold()
        if any(word in name for word in words) and any(d.rglob('*_AP.npy')):
            candidates.append(d)
    if not candidates:
        return None
    return min(candidates, key=lambda d: (len(d.relative_to(folder).parts), str(d)))


def session_files(folder: Path, kind: str):
    subdir = find_data_subdir(folder, kind)
    if kind == 'reference' and subdir is None:
        return []
    root = subdir or folder
    files = sorted(root.rglob('*_AP.npy'), key=lambda f: (file_index(f), str(f)))
    if kind == 'measurement' and subdir is None:
        # If the evaluation folder was not named explicitly, do not treat
        # files inside a reference folder as measurement scans.
        refs = [d for d in folder.rglob('*') if d.is_dir() and any(w in d.name.casefold() for w in ('reference', 'referenz', 'ref'))]
        files = [f for f in files if not any(d == f.parent or d in f.parents for d in refs)]
    if kind == 'measurement':
        evaluation_named = subdir is not None
        if evaluation_named:
            preferred = [f for f in files if f.name.startswith('EIT_')]
            if preferred:
                files = preferred
    return files


def load_files(files):
    if not files:
        return None
    data = np.stack([np.load(f) for f in files])
    if data.ndim != 4 or data.shape[-1] < 2 or data.shape[1] != data.shape[2]:
        raise ValueError(f'Expected (n,n_electrodes,n_electrodes,2) arrays, got {data.shape}')
    return data


def read_session_list(path: Path):
    entries = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        entry = Path(line).expanduser()
        if not entry.is_absolute():
            entry = path.parent / entry
        entries.append(entry.resolve())
    return entries


def read_scan_records(session_json: Path | None):
    """Return scan metadata keyed by the numeric scan index."""
    if session_json is None:
        return {}, {}
    obj = json.loads(session_json.read_text(encoding='utf-8'))
    temps, times = {}, {}
    for rec in obj.get('scans', []):
        idx = rec.get('index')
        if idx is None:
            continue
        idx = int(idx)
        env = rec.get('environment') or {}
        temp = env.get('temperature_c')
        if temp is not None:
            temps[idx] = float(temp)
        raw_time = rec.get('started') or rec.get('timestamp') or env.get('timestamp')
        dt = scan_timestamp(raw_time)
        if dt is not None:
            times[idx] = dt
    return temps, times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, nargs='?', help='Single extracted measurement folder (legacy single-session mode)')
    p.add_argument('--session-dirs', '--sessions', nargs='+', type=Path,
                   help='Session folders to combine. The earliest reference set supplies the fixed baseline; all folders supply measurement scans.')
    p.add_argument('--session-list', type=Path,
                   help='Text file with one session folder per line; lines beginning with # are ignored.')
    p.add_argument('--references', type=Path, help='Folder with homogeneous *_AP.npy reference scans (required for final analysis)')
    p.add_argument('--measurements', type=Path, help='Folder with subsequent *_AP.npy measurement scans; default: INPUT/Evaluation or INPUT')
    p.add_argument('--session', type=Path, help='session.json for legacy single-session mode; auto-detected if present')
    p.add_argument('--baseline-count', type=int, default=20, help='Number of first reference scans in fixed baseline (default: 20)')
    p.add_argument('--output', type=Path, help='Output folder (default: INPUT/stability)')
    p.add_argument('--allow-first-n-as-baseline', action='store_true', help='DEMO ONLY: use first N measurement scans as baseline when references are absent')
    p.add_argument('--water-mass-g', type=float, default=500.0)
    p.add_argument('--nacl-mass-g', type=float, default=1.500)
    p.add_argument('--temperature-uncertainty-k', type=float, default=0.0, help='Optional temperature sensor uncertainty for conductivity range')
    args = p.parse_args()
    if args.baseline_count < 2:
        p.error('--baseline-count must be at least 2')
    if args.session_dirs and args.session_list:
        p.error('Use either --session-dirs or --session-list, not both.')
    session_dirs = args.session_dirs or (read_session_list(args.session_list) if args.session_list else None)
    if session_dirs:
        if args.input or args.references or args.measurements or args.session:
            p.error('Multi-session mode uses the session folders directly; do not also pass INPUT, --references, --measurements, or --session.')
        session_dirs = [d.expanduser().resolve() for d in session_dirs]
        for d in session_dirs:
            if not d.is_dir():
                p.error(f'Session directory does not exist: {d}')
        session_data = {}
        reference_candidates = []
        for session_dir in session_dirs:
            session_json = find_session_metadata(session_dir)
            temps, times = read_scan_records(session_json)
            ref_candidates = session_files(session_dir, 'reference')
            if ref_candidates:
                ref_times = [(times.get(file_index(f)), f) for f in ref_candidates]
                # Pick the first reference chronologically when reference scan
                # timestamps are available. If they are absent, the explicit
                # session-list order is the fallback for choosing the baseline.
                timed_refs = [pair for pair in ref_times if pair[0] is not None]
                if len(timed_refs) == len(ref_times):
                    ref_candidates = [f for _, f in sorted(ref_times, key=lambda pair: (pair[0], str(pair[1])))]
                    first_ref_time = min(t for t, _ in ref_times)
                    reference_candidates.append((first_ref_time, session_dir, ref_candidates, 'timestamp'))
                else:
                    reference_candidates.append((None, session_dir, ref_candidates, 'session-list order'))
            session_data[session_dir] = {'temps': temps, 'times': times}
        if not reference_candidates:
            raise SystemExit('No reference AP files found in any listed session.')
        timed_candidates = [item for item in reference_candidates if item[0] is not None]
        if len(timed_candidates) == len(reference_candidates):
            _, reference_dir, ref_files, reference_selection_method = min(timed_candidates, key=lambda item: item[0])
        else:
            _, reference_dir, ref_files, reference_selection_method = next(
                item for item in reference_candidates if item[1] == session_dirs[0]
            ) if any(item[1] == session_dirs[0] for item in reference_candidates) else reference_candidates[0]
            warnings.warn('Reference timestamps are incomplete; using the first listed session as the fixed baseline.')
        refs = load_files(ref_files[:args.baseline_count])
        all_scans = []
        for session_dir in session_dirs:
            temps = session_data[session_dir]['temps']
            times = session_data[session_dir]['times']
            files = session_files(session_dir, 'measurement')
            if not files:
                raise SystemExit(f'No measurement AP files found in session: {session_dir}')
            for f in files:
                idx = file_index(f)
                dt = times.get(idx)
                if dt is None:
                    # If the acquisition log is absent or incomplete, accept a
                    # timestamp embedded in the AP filename, but never use the
                    # directory order or file modification time as chronology.
                    match = re.search(r'(20\d{2}[-_]?\d{2}[-_]?\d{2}[T_ -]?\d{2}[-:]?\d{2}[-:]?\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)', f.name)
                    dt = scan_timestamp(match.group(1)) if match else None
                if dt is None:
                    raise SystemExit(
                        f'No acquisition timestamp found for {f}. Ensure its session.json contains a scan record with '
                        f'index {idx} and started/timestamp, or include the timestamp in the filename.'
                    )
                all_scans.append({'file': f, 'session': session_dir, 'index': idx,
                                  'timestamp': dt, 'temperature_c': temps.get(idx)})
        all_scans.sort(key=lambda rec: (rec['timestamp'], str(rec['file'])))
        meas_files = [rec['file'] for rec in all_scans]
        meas = load_files(meas_files)
        scan_temperatures = np.array([np.nan if r['temperature_c'] is None else r['temperature_c'] for r in all_scans])
        scan_timestamps = [r['timestamp'] for r in all_scans]
        scan_sessions = [r['session'].name for r in all_scans]
        scan_indices = [r['index'] for r in all_scans]
        output_default = Path.cwd() / 'stability_combined'
        reference_session = str(reference_dir)
    else:
        if args.input is None:
            p.error('Provide INPUT for single-session mode or use --session-dirs/--session-list.')
        session_json = args.session or find_session_metadata(args.input)
        temps, times = read_scan_records(session_json)
        ref_dir = args.references
        meas_dir = args.measurements or (args.input / 'Evaluation' if (args.input / 'Evaluation').is_dir() else args.input)
        ref_files = sorted(ref_dir.rglob('*_AP.npy'), key=lambda f: (file_index(f), str(f))) if ref_dir else []
        refs = load_files(ref_files) if ref_files else None
        meas_files = sorted(meas_dir.rglob('EIT_*_AP.npy'), key=lambda f: (file_index(f), str(f)))
        if not meas_files:
            # Allows a reference-like naming convention for future runs if separated by directory.
            meas_files = sorted(meas_dir.rglob('*_AP.npy'), key=lambda f: (file_index(f), str(f)))
        meas = load_files(meas_files)
        if refs is not None:
            refs = refs[:args.baseline_count]
        # Preserve the former single-session behavior if metadata has no timestamps.
        records = []
        for f in meas_files:
            idx = file_index(f)
            records.append((times.get(idx), f, idx, temps.get(idx)))
        if any(rec[0] is not None for rec in records):
            records.sort(key=lambda rec: (rec[0] is None, rec[0] or datetime.max.replace(tzinfo=timezone.utc), str(rec[1])))
            meas_files = [r[1] for r in records]
            meas = load_files(meas_files)
            scan_timestamps = [r[0] for r in records]
            scan_temperatures = np.array([np.nan if r[3] is None else r[3] for r in records])
            scan_indices = [r[2] for r in records]
        else:
            scan_timestamps = [None] * len(meas_files)
            scan_temperatures = np.array([np.nan] * len(meas_files))
            scan_indices = [file_index(f) for f in meas_files]
        scan_sessions = [args.input.name] * len(meas_files)
        output_default = args.input / 'stability'
        reference_session = str(ref_dir) if ref_dir else None
    if refs is None:
        if not args.allow_first_n_as_baseline:
            raise SystemExit('No separate reference scans found. Provide --references. For a clearly labelled demonstration only, use --allow-first-n-as-baseline.')
        warnings.warn('DEMO: first measurement scans are being used as baseline; these are not homogeneous reference scans.')
        refs, meas = meas[:args.baseline_count], meas[args.baseline_count:]
        ref_files, meas_files = meas_files[:args.baseline_count], meas_files[args.baseline_count:]
        scan_temperatures = scan_temperatures[args.baseline_count:]
        scan_timestamps = scan_timestamps[args.baseline_count:]
        scan_sessions = scan_sessions[args.baseline_count:]
        scan_indices = scan_indices[args.baseline_count:]
    if len(ref_files) < args.baseline_count:
        raise SystemExit(f'Need {args.baseline_count} reference scans; found {len(ref_files)}')
    if meas is None or len(meas_files) == 0:
        raise SystemExit('No subsequent EIT measurement scans found.')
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
    temp_values = scan_temperatures
    kappa = kappa_25 * (1 + ALPHA_PER_K * (temp_values - 25))
    kappa_lo = kappa_25 * (1 + ALPHA_PER_K * (temp_values - args.temperature_uncertainty_k - 25))
    kappa_hi = kappa_25 * (1 + ALPHA_PER_K * (temp_values + args.temperature_uncertainty_k - 25))
    out = args.output or output_default; out.mkdir(parents=True, exist_ok=True)
    if scan_timestamps and all(t is not None for t in scan_timestamps):
        start_time = min(scan_timestamps)
        x = np.array([(t - start_time).total_seconds() / 3600 for t in scan_timestamps])
        x_label = 'time (h)'
    else:
        x = np.arange(len(meas_files))
        x_label = 'Measurement index (timestamps unavailable)'
    fig, ax = plt.subplots(3, 1, figsize=(4, 4), sharex=True, constrained_layout=True)
    
    x_start = 11
    x_stop = x_start+24
    plot_range = np.where((x_start < x) & (x < x_stop))
    
    ax[0].plot(x[plot_range]-x_start, rms_amp[plot_range], label=r'$D_U$ (RMS)', color="black");
    #ax[0].plot(x[plot_range]-x_start, max_amp[plot_range], label=r'$D_U^{\max}$')
    ax[0].set_ylabel(r'$D_U$(t)');
    #ax[0].grid(alpha=.3);
    #ax[0].legend()
    #ax[0].set_xlim(0)
    ax[0].set_ylim(-0.002, 0.022)

    # Paper representation in radians, while calculations and CSV metrics use degrees.
    ax[1].plot(x[plot_range]-x_start, np.deg2rad(rms_phase_deg[plot_range]), label=r'$D_\phi$ (RMS)', color="black")
    #ax[1].plot(x, np.deg2rad(max_phase_deg), label=r'$D_\phi^{\max}$')
    ax[1].set_ylabel(r'$D_\phi(t)$')
    ax[1].set_yticks([0.004, 0.005, 0.006, 0.007])
    #ax[1].grid(alpha=.3)
    #ax[1].legend()
    
    if np.isfinite(temp_values).any():
        ax[2].plot(x[plot_range]-x_start, temp_values[plot_range], color='black', label='Temperature')
        ax[2].set_ylabel('temperature (°C)');
        #ax[2].legend(loc='upper left')
        ax[2].set_xlabel(x_label);
        #ax[2].grid(alpha=.3)
        #ax[2].set_xlim(0)
        #ax[2].set_ylim(19.8, 21.6)
        ax[2].set_yticks([20,20.5,21,21.5])
        
    if np.isfinite(kappa).any():
        axk = ax[2].twinx();
        axk.plot(x[plot_range]-x_start, kappa[plot_range], color='black', alpha=.65, label='conductivity')
        axk.set_ylabel('conductivity (S/m)')
        #axk.legend(loc='lower right')
        #axk.set_ylim(19.8, 21.6)
    fig.savefig(out / 'longterm_stability.png', dpi=220); plt.close(fig)
    with (out/'stability_metrics.csv').open('w', newline='', encoding='utf-8') as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(['measurement_order','timestamp_utc','elapsed_hours','session','scan_index','source_file',
                         'rms_normalized_amplitude_deviation','max_abs_normalized_amplitude_deviation',
                         'rms_phase_deg','max_abs_phase_deg','ambient_air_temperature_c',
                         'estimated_conductivity_S_m','estimated_conductivity_low_S_m','estimated_conductivity_high_S_m'])
        for i, (fpath, timestamp, sess, idx) in enumerate(zip(meas_files, scan_timestamps, scan_sessions, scan_indices)):
            ts = timestamp.isoformat() if timestamp is not None else ''
            elapsed = x[i] if x_label == 'Elapsed time (h)' else ''
            writer.writerow([i, ts, elapsed, sess, idx, fpath.name, rms_amp[i], max_amp[i],
                             rms_phase_deg[i], max_phase_deg[i], temp_values[i], kappa[i], kappa_lo[i], kappa_hi[i]])
    # Diagnostics are calculated only for the N scans used in the fixed
    # baseline, even when the reference folder contains additional scans.
    np.savetxt(out/'reference_quality.csv', np.column_stack((np.arange(len(ref_rms_amp)), ref_rms_amp, ref_rms_phase_deg, outlier_flags.astype(int))), delimiter=',', comments='', fmt=['%d','%.9g','%.9g','%d'], header='reference_index,rms_normalized_amplitude_deviation,rms_phase_deviation_deg,outlier_flag')
    finite_k = kappa[np.isfinite(kappa)]
    finite_times = [t for t in scan_timestamps if t is not None]
    summary = {'reference_scans_used': args.baseline_count, 'reference_session': reference_session,
      'reference_outlier_indices_flagged': np.flatnonzero(outlier_flags).tolist(),
      'session_directories': [str(d) for d in session_dirs] if session_dirs else [str(args.input)],
      'reference_selection_method': reference_selection_method if session_dirs else 'explicit --references directory',
      'measurement_scans': len(meas_files), 'valid_channel_count': int(channel_mask.sum()),
      'measurement_start_utc': min(finite_times).isoformat() if finite_times else None,
      'measurement_end_utc': max(finite_times).isoformat() if finite_times else None,
      'measurement_duration_hours': (max(finite_times)-min(finite_times)).total_seconds()/3600 if finite_times else None,
      'measurement_order': 'chronological acquisition timestamp' if finite_times else 'file scan index; acquisition timestamps unavailable',
      'raw_AP_amplitude_unit': 'V_peak', 'amplitude_normalization': 'A[i,j] / A[i,(i+1) mod n] for each scan and excitation row',
      'phase_internal_unit': 'degree', 'phase_plot_unit': 'radian',
      'nacl_mass_g': args.nacl_mass_g, 'water_mass_g': args.water_mass_g, 'nacl_mass_fraction_percent': mass_fraction_pct,
      'conductivity_estimate_method': 'Approximate 0.3 wt% NaCl reference at 25 C (0.569 S/m), linearly scaled by mass fraction and 2.12%/K; ambient air temperature is used only as a proxy and is not a solution conductivity measurement',
      'estimated_conductivity_min_S_m': float(np.nanmin(finite_k)) if finite_k.size else None,
      'estimated_conductivity_max_S_m': float(np.nanmax(finite_k)) if finite_k.size else None,
      'estimated_temperature_min_C': float(np.nanmin(temp_values)) if np.isfinite(temp_values).any() else None,
      'estimated_temperature_max_C': float(np.nanmax(temp_values)) if np.isfinite(temp_values).any() else None,
      'max_rms_amplitude_deviation': float(np.nanmax(rms_amp)), 'max_abs_amplitude_deviation': float(np.nanmax(max_amp)),
      'max_rms_phase_deviation_deg': float(np.nanmax(rms_phase_deg)), 'max_abs_phase_deviation_deg': float(np.nanmax(max_phase_deg))}
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2)); print(f'Wrote outputs to: {out}')

if __name__ == '__main__': main()
