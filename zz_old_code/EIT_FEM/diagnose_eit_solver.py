"""Diagnose EIT-FEM 0.2.0 without editing its source or tolerances.

Place in the EIT_FEM project folder and run in the existing environment:
 OPENBLAS_NUM_THREADS=1 python -u -X faulthandler diagnose_eit_solver.py
Reports are saved in a new results/solver_diagnose_TIMESTAMP directory.
Extra copies/checks alter allocation timing: a successful diagnostic run alone
cannot rule out a memory-lifetime error in the ordinary run.
"""
import argparse
import contextlib
from datetime import datetime
import faulthandler
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import sys
import traceback


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/phantom_single.json')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    root = Path(args.output or ('results/solver_diagnose_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    root.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'python': sys.version, 'executable': sys.executable,
              'platform': platform.platform(), 'events': [],
              'environment': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OPENBLAS_CORETYPE',
                  'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'LD_LIBRARY_PATH', 'LD_PRELOAD', 'CONDA_PREFIX')}}
    def event(stage, **values):
        report['events'].append({'stage': stage, **values})
        tmp = root/'report.tmp'
        tmp.write_text(json.dumps(report, indent=2, allow_nan=True), encoding='utf-8')
        tmp.replace(root/'report.json')
        print(stage, json.dumps(values, allow_nan=True), flush=True)
    event('start')
    try:
        import numpy as np
        import scipy
        import eit_fem.solver as solver
        from eit_fem.config import load_config
        from eit_fem.phantom_workflow import run_scene
        report['versions'] = {k: version(k) for k in ('numpy', 'scipy', 'gmsh', 'scikit-fem')}
        report['solver_file'] = str(Path(solver.__file__).resolve())
        report['solver_sha256'] = hashlib.sha256(Path(solver.__file__).read_bytes()).hexdigest()
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            np.show_config()
            scipy.show_config()
            if hasattr(np, 'show_runtime'):
                np.show_runtime()
        report['numeric_runtime'] = stream.getvalue()
        cfg = load_config(args.config)
        (root/'config_used.json').write_text(json.dumps(cfg, indent=2))

        def digest(*arrays):
            h = hashlib.sha256()
            for a in arrays:
                a = np.asarray(a)
                h.update(str((a.shape, a.dtype)).encode())
                h.update(np.ascontiguousarray(a).tobytes())
            return h.hexdigest()

        def matrix_digest(a):
            return digest(a.data, a.indices, a.indptr)

        def relative_columns(a, x, b):
            # Separate sparse matrix-vector calls: independent of sparse matmat.
            errors = []
            for j in range(b.shape[1]):
                e = a @ np.ascontiguousarray(x[:, j]) - b[:, j]
                errors.append(float(np.sqrt(np.sum(np.abs(e)**2)) /
                                    max(np.sqrt(np.sum(np.abs(b[:, j])**2)), 1e-300)))
            return errors

        real_splu = solver.splu
        real_solve = solver.CEMSystem.solve
        counter = [0]

        def traced_splu(a, *pos, **kw):
            counter[0] += 1
            label = f'system_{counter[0]}'
            check_a = a.copy()
            before = matrix_digest(a)
            delta = a - a.T
            event(label+'.factorization_start', shape=list(a.shape), nnz=a.nnz,
                  finite=bool(np.isfinite(a.data).all()), matrix_sha256=before,
                  asymmetry_max=float(np.max(np.abs(delta.data))) if delta.nnz else 0.)
            factor = real_splu(a, *pos, **kw)
            event(label+'.factorization_done', matrix_unchanged=matrix_digest(a) == before)

            class TracedFactor:
                def solve(self, b, *solve_pos, **solve_kw):
                    b_copy = b.copy()
                    before_b = digest(b)
                    event(label+'.backsolve_start', rhs_shape=list(b.shape))
                    y = factor.solve(b, *solve_pos, **solve_kw)
                    before_y = digest(y)
                    errors = relative_columns(check_a, y, b_copy)
                    event(label+'.backsolve_done', rhs_unchanged=digest(b) == before_b,
                          solution_unchanged_during_check=digest(y) == before_y,
                          finite=bool(np.isfinite(y).all()), reduced_residual_per_drive=errors)
                    return y
            return TracedFactor()

        def traced_solve(system, currents):
            label = f'system_{counter[0]}'
            def state():
                return {'matrix': matrix_digest(system.matrix),
                        'surface_integrals': digest(*system.surface_integrals),
                        'areas_contacts': digest(system.areas, system.z), 'currents': digest(currents)}
            before = state()
            event(label+'.cem_solve_start')
            solution = real_solve(system, currents)
            after = state()
            x = np.vstack((solution.dof_potential.T, solution.electrode_potential.T))
            rhs = np.zeros_like(x)
            rhs[system.n:] = np.asarray(currents).T
            # Use einsum without BLAS dispatch for the independent current check.
            integrals = np.stack([np.einsum('ij,j->i', solution.dof_potential, b, optimize=False)
                                  for b in system.surface_integrals], axis=1)
            recovered = (solution.electrode_potential * system.areas - integrals) / system.z
            independent_current_error = float(np.max(np.abs(recovered-currents)) / np.max(np.abs(currents)))
            event(label+'.cem_solve_done', arrays_unchanged={k: before[k] == after[k] for k in before},
                  reported_residual=solution.residual_relative,
                  reported_current_error=solution.current_error_relative,
                  full_residual_per_drive=relative_columns(system.matrix, x, rhs),
                  independent_current_error=independent_current_error,
                  recovered_current_disagreement=float(np.max(np.abs(recovered-solution.recovered_currents))))
            return solution

        solver.splu = traced_splu
        solver.CEMSystem.solve = traced_solve
        try:
            run_scene(cfg, root/'calculation', save_highres=False, plots=False)
        finally:
            solver.splu = real_splu
            solver.CEMSystem.solve = real_solve
        report['status'] = 'complete'
        event('finished')
        return 0
    except BaseException as exc:
        report['status'] = 'failed'
        event('failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        return 1
    finally:
        print(f'\nPlease send: {root / "report.json"}', flush=True)
        print(f'If present: {root / "calculation" / "metadata.json"}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
