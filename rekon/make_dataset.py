#!/usr/bin/env python3
"""
make_dataset.py - simulate training / test data with the FEM forward model of ../eit3d_simulation.

Per sample: 1-5 random spherical gas bubbles (diameter 8-30 mm) between the outer rings,
CEM forward solve on the chosen mesh, clean difference matrix  dV = V(bubbles) - V(water)  (nE x nM).
Noise is NOT stored - it is added on the fly during training (random SNR per sample).

Output directory:
    meta.npz          mask, rms_ref, protocol, mesh name, sensor parameters
    shard_0000.npz    dv (n, nE, nM) float32, bubbles (n, 8, 4) [m], seed (n,)
    ...

Examples
    python make_dataset.py --n 10000 --mesh inverse --out data/train            # ~45 min on 11 cores
    python make_dataset.py --n 300   --mesh forward --out data/test --seed 999  # other mesh: no inverse crime
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one FEM solve per process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

from common import MESH_PRESETS, bubbles_to_array, build_sensor, sample_bubbles  # noqa: E402
from core.fem import CEMSolver  # noqa: E402
from core.mesh import Mesh  # noqa: E402
from forward.phantom import conductivity  # noqa: E402

_W = {}


def _init(args):
    cfg, el, prot = build_sensor(args.pattern, args.measurement, args.diameter)
    mesh = Mesh(el, cfg.length, MESH_PRESETS[args.mesh])
    solver = CEMSolver(mesh, cfg.z_contact)
    _, U0 = solver.factorize(np.full(mesh.n_elem, cfg.sigma_water)).solve(prot.I)
    _W.update(cfg=cfg, el=el, prot=prot, mesh=mesh, solver=solver, V0=prot.full_matrix(U0), args=args)


def _sample(seed):
    w = _W
    cfg, prot, a = w["cfg"], w["prot"], w["args"]
    rng = np.random.default_rng(seed)
    bubbles = sample_bubbles(cfg, w["el"], rng, (a.n_min, a.n_max), (a.d_min, a.d_max))
    sigma, _ = conductivity(w["mesh"], bubbles, cfg.sigma_water, cfg.sigma_gas)
    _, U = w["solver"].factorize(sigma).solve(prot.I)
    dv = (prot.full_matrix(U) - w["V0"]) * prot.mask
    return seed, dv.astype(np.float32), bubbles_to_array(bubbles)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--n", type=int, default=10000, help="number of samples")
    ap.add_argument("--out", default="data/train")
    ap.add_argument("--mesh", default="inverse", choices=list(MESH_PRESETS))
    ap.add_argument("--pattern", default="64N")
    ap.add_argument("--measurement", default="single", choices=["single", "adjacent"])
    ap.add_argument("--diameter", type=float, default=124.0, help="pipe diameter [mm]")
    ap.add_argument("--n-min", type=int, default=1)
    ap.add_argument("--n-max", type=int, default=5)
    ap.add_argument("--d-min", type=float, default=8.0, help="min bubble diameter [mm]")
    ap.add_argument("--d-max", type=float, default=30.0, help="max bubble diameter [mm]")
    ap.add_argument("--seed", type=int, default=0, help="sample i uses seed (seed * 10^7 + i)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--shard", type=int, default=500, help="samples per file")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in sorted(out.glob("shard_*.npz")):           # resume an interrupted run
        done |= set(np.load(f)["seed"].tolist())
    seeds = [a.seed * 10_000_000 + i for i in range(a.n)]
    todo = [s for s in seeds if s not in done]
    k0 = len(list(out.glob("shard_*.npz")))

    _init(a)
    w = _W
    np.savez(out / "meta.npz", mask=w["prot"].mask, exc=w["prot"].exc, pattern=a.pattern,
             measurement=a.measurement, mesh=a.mesh, diameter=a.diameter,
             rms_ref=float(np.sqrt(np.mean(w["V0"][w["prot"].mask] ** 2))),
             sigma_water=w["cfg"].sigma_water, n_nodes=w["mesh"].n_nodes)
    print(f"{a.mesh} mesh: {w['mesh'].summary()}")
    print(f"{len(done)} samples present, {len(todo)} to simulate with {a.workers} workers -> {out}")
    if not todo:
        return

    t0, buf, k = time.time(), [], k0
    with Pool(a.workers, initializer=_init, initargs=(a,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_sample, todo, chunksize=4), 1):
            buf.append(r)
            if len(buf) == a.shard or i == len(todo):
                s, dv, b = zip(*buf)
                np.savez(out / f"shard_{k:04d}.npz", seed=np.array(s), dv=np.stack(dv), bubbles=np.stack(b))
                k, buf = k + 1, []
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {el/60:.1f} min elapsed, ~{el/i*(len(todo)-i)/60:.1f} min left",
                      flush=True)


if __name__ == "__main__":
    main()
