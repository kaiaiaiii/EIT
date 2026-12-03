"""Explicit hardware workflow derived from Measurement4_automated.py."""
from pathlib import Path
from contextlib import ExitStack
from datetime import datetime
import json
import time
import warnings
import numpy as np
from .evaluation import evaluate
from .reference import build_reference, save_normalized

def format_warning(message, category, filename, lineno, line=None):
    return f"{filename}:{lineno}: {category.__name__}: {message}\n"

warnings.formatwarning = format_warning

def wait_complete(logic, timeout=60):
    deadline = time.monotonic()+timeout
    while not logic.is_processing_complete():
        if time.monotonic() > deadline:
            raise TimeoutError('Saleae capture/processing timed out')
        time.sleep(0.1)


def export_checked(logic, path, *, capture_s, sample_rate_hz, attempts=3,):
    from pathlib import Path
    from uuid import uuid4
    import time
    import numpy as np
    import saleae
    from .evaluation import read_csv

    if attempts < 1:
        raise ValueError("attempts muss mindestens 1 sein")

    path = Path(path).resolve()
    last_error = None

    def check_csv(candidate):
        data = read_csv(candidate)
        t = data[:, 0]
        dt = np.diff(t)

        if np.any(dt <= 0):
            raise ValueError("Zeitstempel steigen nicht streng monoton")

        if not np.allclose(dt, np.median(dt), rtol=0.02, atol=1e-9):
            raise ValueError("Unregelmäßige Zeitabstände oder Datenlücken")

        # Toleranz für gerundete Aufnahmelängen:
        # 1 % der Sollzeit, mindestens 20 ms.
        tolerance_s = max(0.02, 0.01 * capture_s)
        sample_period = 1.0 / sample_rate_hz

        expected_samples = round(capture_s * sample_rate_hz)
        tolerance_samples = max(
            2, int(np.ceil(tolerance_s * sample_rate_hz))
        )

        # Auch einen fehlenden Anfang der Aufnahme erkennen.
        if abs(t[0]) > 2 * sample_period:
            raise ValueError(
                f"CSV beginnt bei {t[0]:.6f} s statt nahe 0 s"
            )

        # Die letzte Zeile liegt eine Sampleperiode vor Aufnahmeende.
        exported_duration = t[-1] + sample_period

        if abs(exported_duration - capture_s) > tolerance_s:
            raise ValueError(
                f"CSV-Aufnahmedauer {exported_duration:.6f} s; "
                f"erwartet {capture_s:.6f} ± {tolerance_s:.6f} s"
            )

        if abs(len(t) - expected_samples) > tolerance_samples:
            raise ValueError(
                f"CSV enthält {len(t)} Datenzeilen; "
                f"erwartet {expected_samples} ± {tolerance_samples}"
            )

    for attempt in range(1, attempts + 1):
        candidate = path.with_name(
            f"{path.stem}.export-{uuid4().hex[:12]}.csv"
        )

        try:
            logic.export_data2(
                str(candidate),
                digital_channels=[],
                analog_channels=list(range(16)),
                format="csv",
                analog_format="voltage",
            )
        except saleae.Saleae.CommandNAKedError as exc:
            last_error = exc
        else:
            try:
                check_csv(candidate)
            except (UnicodeError, ValueError, OSError) as exc:
                last_error = exc
            else:
                # Erst eine geprüfte Datei erhält den endgültigen Namen.
                candidate.replace(path)
                return

        print(
            f"CSV-Export {attempt}/{attempts} fehlgeschlagen: "
            f"{last_error}"
        )
        if candidate.exists():
            print(f"Fehlerhafte Datei zur Diagnose: {candidate}")

        if attempt < attempts:
            time.sleep(1)

    raise RuntimeError(
        f"Kein gültiger CSV-Export nach {attempts} Versuchen; "
        "Aufnahme bleibt in Logic geöffnet."
    ) from last_error



def capture(logic, fgen, mux, path, cfg):
    """One adjacent drive scan. Always disable output and disconnect relays."""
    acquisition = cfg['acquisition']
    pins = acquisition['electrode_pins']
    start = None
    try:
        mux.clear()
        mux.select(acquisition['current_channel'], pins[0])
        mux.update()
        fgen.enable()
        time.sleep(2*acquisition['pre_s'])
        logic.capture_start()
        start = time.monotonic()
        time.sleep(acquisition['pre_s'])
        for i in range(16):
            mux.clear()
            mux.select(acquisition['ground_channel'],pins[i])
            mux.select(acquisition['ground_channel_redundant'],pins[i])
            mux.select(acquisition['current_channel'],pins[(i+1)%16])
            mux.update()
            time.sleep(acquisition['dwell_s'])
        scan_elapsed = time.monotonic()-start
        mux.clear()
        mux.select(acquisition['current_channel'],pins[0])
        mux.update()
        time.sleep(acquisition['post_s'])
    finally:
        try:
            fgen.disable()
        finally:
            mux.reset()
            
     # Abschlussbestätigung des vorher gestarteten CAPTURE empfangen – nur einmal!
    logic._recv()
    print("Logic: capture acknowledged")
    
    # Anschließend auf abgeschlossene Datenverarbeitung warten.
    wait_complete(logic)
    print("Logic: processing complete")
    
    export_checked(logic, path, capture_s=cfg["acquisition"]["capture_s"], sample_rate_hz=cfg["acquisition"]["sample_rate_hz"], attempts=3,)
    
    logic.close_all_tabs()

    # Prüfung der Messdauer
    if scan_elapsed >= acquisition['capture_s']:#-0.1:
        #raise RuntimeError(f'Scan took {scan_elapsed:.2f} s; increase capture_s. Raw CSV retained.')
        warnings.warn(f'Scan took {scan_elapsed:.2f} s; increase capture_s. Raw CSV retained.')
        
    # CSV-Export abgeschlossen und Exportdatei geprüft
    return scan_elapsed


def validate_config(cfg):
    reference = cfg.setdefault('reference', {})
    reference.setdefault('count', 10)
    reference.setdefault('interval_s', 10.0)
    reference.setdefault('save_normalized', True)
    reference.setdefault('min_amplitude_v', 1e-6)
    if type(reference['count']) is not int or reference['count'] < 2:
        raise ValueError('reference.count must be an integer >= 2')
    for name, value in [('reference.interval_s', reference['interval_s']),
                        ('acquisition.interval_s', cfg['acquisition']['interval_s']),
                        ('settle_s', cfg['settle_s'])]:
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and >= 0')
    if not np.isfinite(reference['min_amplitude_v']) or reference['min_amplitude_v'] <= 0:
        raise ValueError('reference.min_amplitude_v must be finite and > 0')
    a = cfg['acquisition']
    pins = a['electrode_pins']
    if len(pins) != 16 or len(set(pins)) != 16 or any(type(i) is not int or not 0 <= i < 32 for i in pins):
        raise ValueError('electrode_pins must contain 16 distinct integers in 0..31')
    if sorted(a['channel_order']) != list(range(16)):
        raise ValueError('channel_order must be a permutation of 0..15')
    if a['current_channel'] == a['ground_channel'] or any(c not in range(4) for c in (a['current_channel'],a['ground_channel'])):
        raise ValueError('Invalid current/ground MUX channels')
    if not 0 < a['frequency_hz'] < a['sample_rate_hz']/2 or a['amplitude_v'] <= 0:
        raise ValueError('Invalid excitation/sample rate/amplitude')
    if a['pre_s'] < 0 or a['post_s'] < 0 or a['dwell_s'] <= cfg['evaluation']['transient_s']:
        raise ValueError('Invalid timing; dwell_s must exceed evaluation transient_s')
#    if a['capture_s'] <= a['pre_s']+16*a['dwell_s']+a['post_s']:
#        raise ValueError('capture_s must also leave time for serial switching commands')
    if not cfg['ports']['generator'] or not cfg['ports']['mux']:
        raise ValueError('Set ports.generator and ports.mux to the replacement PC serial ports')
    if cfg['robot']['enabled'] and not cfg['robot']['host']:
        raise ValueError('Set robot.host for the current installation')
    if cfg['water_level']['enabled'] and not cfg['water_level']['port']:
        raise ValueError('Set water_level.port')
    channels = [a['current_channel'], a['ground_channel'], a['ground_channel_redundant'],]
    if len(set(channels)) != 3 or any(type(c) is not int or c not in range(4) for c in channels):
        raise ValueError(
            'Stromkanal und beide GND-Kanäle müssen verschieden sein '
            'und zwischen 0 und 3 liegen.'
        )


def run(config_path, output, count=2):
    """Acquire references, then count object scans (0 = reference series only)."""
    if type(count) is not int or count < 0:
        raise ValueError('count must be an integer >= 0; references are additional')
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    validate_config(cfg)
    a = cfg['acquisition']
    out = Path(output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    metadata = {'started': datetime.now().astimezone().isoformat(), 'config': cfg,
                'status': 'initializing', 'schema_version': 2,
                'requested_measurements': count, 'reference_scans': [], 'scans': []}
    def save_meta():
        temporary = out/'session.json.tmp'
        temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
        temporary.replace(out/'session.json')
    save_meta()
    with ExitStack() as stack:
        # A cleanup failure is recorded without preventing the remaining closes.
        def register(resource):
            def close():
                try:
                    resource.close()
                except Exception as exc:
                    warnings.warn(f'Cleanup failed: {exc}')
            stack.callback(close)
            return resource
        try:
            # Load the model before touching any hardware.
            recon = None
            if cfg['reconstruction']['enabled'] and count:
                from .reconstruction import image_reconstruction, DEFAULT_WEIGHTS
                weights = cfg['reconstruction'].get('weights')
                recon = image_reconstruction((config_path.parent/weights).resolve() if weights else DEFAULT_WEIGHTS,
                                             batchnorm=cfg['reconstruction']['batchnorm'])
            from .drivers.HM8150 import HM8150
            from .drivers.MUX import switch
            import saleae
            fgen = register(HM8150(cfg['ports']['generator'],verbose=False))
            fgen.disable()
            mux = register(switch(cfg['ports']['mux'],verbose=False))
            mux.reset()
            fgen.write(frequency=a['frequency_hz'],amplitude=a['amplitude_v'],wave='SIN')
            logic = saleae.Saleae(quiet=cfg['acquisition']['quiet_saleae'])
            # This legacy wrapper exposes its socket; bound stalled API replies.
            if hasattr(logic, '_s'):
                logic._s.settimeout(60)
                stack.callback(logic._s.close)
            logic.set_active_channels(digital=[],analog=list(range(16)))
            logic.set_sample_rate((0,int(a['sample_rate_hz'])))
            logic.set_num_samples(int(round(a['sample_rate_hz']*a['capture_s'])))
            camera = None
            if cfg['camera']['enabled']:
                from .camera import Camera
                folder = cfg['camera'].get('calibration_dir')
                camera = register(Camera(cfg['camera']['index'],
                    (config_path.parent/folder).resolve() if folder else None, cfg['camera']['resolution']))
            level = None
            if cfg['water_level']['enabled']:
                from .drivers.leveling import WaterLevel
                level = register(WaterLevel(cfg['water_level']['port']))
            robot = None
            phantoms = []
            if cfg['robot']['enabled']:
                from .robot import RoboticArm as robot
                from .robot import Class_Phantom as cp
                robot.connect(cfg['robot']['host'], cfg['robot']['gripper_id'])
                register(robot)
                shell = cp.Shell(cfg['robot']['dish_diameter_m'], cfg['robot']['dish_center_m'])
                for p in cfg['robot']['phantoms']:
                    cls = {'ellipse':cp.Phantom_Ellipse, 'triangle':cp.Phantom_Triangle,
                           'rectangle':cp.Phantom_Rectangle}[p['shape']]
                    phantoms.append(cls(p['a_m'],p['b_m'],p['home_m']))
                if not phantoms:
                    raise ValueError('No robot phantoms configured')
                    
            environment_sensor = None
            env_cfg = cfg.get("environment", {})

            if env_cfg.get("enabled", False):
                from .drivers.environment_sensor import EnvironmentSensor

                environment_sensor = register(EnvironmentSensor(
                    port = env_cfg["port"],
                    baudrate = env_cfg.get("baudrate", 115200),
                    timeout_s = env_cfg.get("timeout_s", 5.0),
                ))   
                    
            ref_cfg = cfg['reference']
            ref_dir = out/'Reference'
            ref_dir.mkdir()
            next_capture_at = None

            def acquire(index, *, reference):
                nonlocal next_capture_at
                folder = ref_dir if reference else out
                prefix = 'REF' if reference else 'EIT'
                interval_s = ref_cfg['interval_s'] if reference else a['interval_s']
                time.sleep(cfg['settle_s'])
                if next_capture_at is not None:
                    remaining = next_capture_at - time.monotonic()
                    if remaining > 0:
                        print(f'Nächste Aufnahme in {remaining:.0f} Sekunden.')
                    while time.monotonic() < next_capture_at:
                        time.sleep(min(1.0, max(0.0, next_capture_at-time.monotonic())))
                image = camera.snapshot(folder/f'{prefix}_DSC_{index:04d}.JPG') if camera else None
                raw = folder/f'{prefix}_{index:04d}.csv'
                environment_data = None
                if environment_sensor is not None:
                    environment_data = environment_sensor.read_or_error()
                    if environment_data['status'] == 'ok':
                        print(f"Umgebung: {environment_data['temperature_c']:.2f} °C, "
                              f"{environment_data['relative_humidity_percent']:.2f} % rF")
                    else:
                        print(f"Umgebungssensor: {environment_data['error']}")
                entry = {'index': index, 'raw': str(raw.relative_to(out)),
                         'reference': reference, 'environment': environment_data,
                         'started': datetime.now().astimezone().isoformat(),
                         'status': 'capturing'}
                entries = metadata['reference_scans'] if reference else metadata['scans']
                entries.append(entry)
                save_meta()
                # Start-to-start spacing; captures/exports never overlap.
                next_capture_at = time.monotonic() + interval_s
                try:
                    entry['scan_elapsed_s'] = capture(logic, fgen, mux, raw, cfg)
                    entry['status'] = 'exported'
                    entry['capture_finished'] = datetime.now().astimezone().isoformat()
                    save_meta()
                    evaluation_cfg = dict(cfg['evaluation'])
                    # Explicit per-series folder prevents references and objects colliding.
                    evaluation_cfg['output_dir'] = folder/'Evaluation'
                    ap_file = evaluate(raw, a['frequency_hz'], channel_order=a['channel_order'],
                                       **evaluation_cfg)
                    entry['amplitude_phase'] = str(ap_file.relative_to(out))
                    if image is not None and cfg['camera']['evaluate_image']:
                        from .evaluation_image import evaluate_img
                        try:
                            evaluate_img(image)
                        except Exception as exc:
                            entry['image_evaluation_error'] = str(exc)
                            warnings.warn(f'Image evaluation failed; voltage data retained: {exc}')
                    entry['status'] = 'complete'
                    return ap_file, entry
                except BaseException as exc:
                    entry['status'] = 'failed'
                    entry['error'] = f'{type(exc).__name__}: {exc}'
                    raise
                finally:
                    save_meta()

            metadata['status'] = 'awaiting_empty_dish'
            save_meta()
            
            #input(f"Schale ohne Phantome, Füllstand einstellen. Enter startet "
            #      f"{ref_cfg['count']} Referenzaufnahmen: ")
            
            if level:
                level.check_waterlevel()
            metadata['status'] = 'reference'
            save_meta()
            reference_files = []
            for index in range(ref_cfg['count']):
                print(f"Referenz {index+1}/{ref_cfg['count']}")
                ap_file, _ = acquire(index, reference=True)
                reference_files.append(ap_file)
            reference_path = build_reference(reference_files, ref_dir,
                                             metadata['reference_scans'],
                                             min_amplitude_v=ref_cfg['min_amplitude_v'])
            metadata['reference'] = {
                'amplitude_phase': str(reference_path.relative_to(out)),
                'statistics': 'Reference/REF_statistics.npz',
                'summary': 'Reference/reference.json',
                'count': len(reference_files),
            }
            save_meta()
            reference_ap = np.load(reference_path, allow_pickle=False)
            if recon:
                # The archived network retains its original preprocessing.
                recon.run('homogeneous_image', reference_ap)
            if count and not robot:
                metadata['status'] = 'awaiting_objects'
                save_meta()
                #input('Referenzserie fertig. Jetzt Phantome platzieren, Füllstand prüfen. '
                #      'Enter startet die Messreihe: ')
                if level:
                    level.check_waterlevel()
            # No reference-series deadline carries over into the object series.
            next_capture_at = None
            metadata['status'] = 'measuring'
            save_meta()
            for index in range(count):
                print(f'Messung {index+1}/{count}')
                if robot:
                    robot.GetNewPositions(phantoms, shell)
                    robot.GetPlots(phantoms, shell)
                    plot = phantoms[-1].plot
                    plot.savefig(out/f'PLOT_{index:04d}.png')
                    robot.plt.close(plot)
                    coords = [{'shape':p.ClassName, 'position_m':p.position,
                               'angle_deg':p.Drehwinkel, 'rotation_vector_xy':p.rotation_Roboter}
                              for p in phantoms]
                    (out/f'coordinates_{index:04d}.json').write_text(json.dumps(coords, indent=2))
                    if level:
                        level.openservo()
                    robot.GetAndPlacePhantoms(phantoms, shell)
                try:
                    if robot and level and index % 25 == 0:
                        level.check_waterlevel()
                    ap_file, entry = acquire(index, reference=False)
                finally:
                    if robot:
                        robot.ReturnPhantoms(phantoms, shell)
                ap = np.load(ap_file, allow_pickle=False)
                entry['reference_amplitude_phase'] = str(reference_path.relative_to(out))
                if ref_cfg['save_normalized']:
                    normalized_path = ap_file.with_name(ap_file.stem.removesuffix('_AP')+'_normalized.npz')
                    save_normalized(ap, reference_ap, normalized_path,
                                    min_amplitude_v=ref_cfg['min_amplitude_v'])
                    entry['normalized'] = str(normalized_path.relative_to(out))
                if recon:
                    y = recon.run('meas', ap)
                    if y is not None:
                        from .outputs import save_reconstruction
                        save_reconstruction(y, ap_file.parent/f'Recon_{index:04d}',
                            {'reference': str(reference_path.relative_to(out)),
                             'measurement': str(ap_file.relative_to(out)),
                             'batchnorm': cfg['reconstruction']['batchnorm']})
                save_meta()
            metadata['status'] = 'complete'
            metadata['finished'] = datetime.now().astimezone().isoformat()
        except BaseException as exc:
            metadata['status'] = 'failed'
            metadata['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            save_meta()
    return out
