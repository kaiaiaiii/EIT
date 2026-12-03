#!/usr/bin/env python3
"""
make_dataset.py - simulate training / validation / test data for the TSS-ConvNet (any pattern).

Per sample: 1-5 random spherical gas bubbles (diameter 8-30 mm) between the outer rings,
CEM forward solve, clean difference matrix dV = V(bubbles) - V(water) of shape (nE, nM).
See learned/data.py for the file format. Interrupted runs resume (seeds already stored are skipped).

    python make_dataset.py --pattern 64N3D --n 10000 --mesh inverse --out data/64N3D/train
    python make_dataset.py --pattern 64N3D --n 500   --mesh inverse --out data/64N3D/val  --seed 1
    python make_dataset.py --pattern 64N3D --n 300   --mesh forward --out data/64N3D/test --seed 2
Training on the 'inverse' mesh and testing on the finer 'forward' mesh avoids the inverse crime.
"""
import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one FEM solve per worker process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from core.config import MESH_PRESETS  # noqa: E402
from learned.data import generate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--n", type=int, default=10000, help="number of samples")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pattern", default="64N3D", help="excitation pattern (see core/patterns.py)")
    ap.add_argument("--measurement", default="single", choices=["single", "adjacent"])
    ap.add_argument("--diameter", type=float, default=124.0, help="pipe diameter [mm]")
    ap.add_argument("--drive-rings", default="mid,top,bottom")
    ap.add_argument("--mesh", default="inverse", choices=list(MESH_PRESETS))
    ap.add_argument("--n-min", type=int, default=1)
    ap.add_argument("--n-max", type=int, default=5)
    ap.add_argument("--d-min", type=float, default=8.0, help="min bubble diameter [mm]")
    ap.add_argument("--d-max", type=float, default=30.0, help="max bubble diameter [mm]")
    ap.add_argument("--seed", type=int, default=0, help="sample i uses seed (seed * 10^7 + i)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--shard", type=int, default=500, help="samples per file")
    a = ap.parse_args()
    generate(a.out, a.n, a.pattern, a.measurement, a.diameter, tuple(s.strip() for s in a.drive_rings.split(",")),
             a.mesh, a.n_min, a.n_max, a.d_min, a.d_max, a.seed, a.workers, a.shard,
             log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
