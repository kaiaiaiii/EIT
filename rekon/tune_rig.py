#!/usr/bin/env python3
"""
tune_rig.py - lambda of one-step and Gauss-Newton Tikhonov for the measured rig data, chosen on SIMULATED rig
validation data (data/rig_val, forward mesh) with the measurement's conditions:
    electrode masks of the series, white noise (--snr) and electrode / channel gain errors (--gain),
    re-referenced like the measured data. No measured labels are used.

    python tune_rig.py --data data/rig_val --exp data/exp/dataset1.npz
"""
import argparse
import json
import time

import numpy as np

from classical import Classical, _score
from common import add_noise, array_to_bubbles
from experiment import reref
from train import load_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rig_val")
    ap.add_argument("--exp", default="data/exp/dataset1.npz")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--n-gn", type=int, default=8)
    ap.add_argument("--snr", type=float, default=37.0)
    ap.add_argument("--gain", type=float, default=0.017)
    ap.add_argument("--lams", type=float, nargs="+", default=[1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])
    ap.add_argument("--gn-lams", type=float, nargs="+", default=[1e-2, 3e-2, 1e-1, 3e-1])
    ap.add_argument("--out", default="results/exp/tune_rig.json")
    a = ap.parse_args()
    meta, dv, bub = load_dir(a.data)
    dv, bub = dv[:a.n], bub[:a.n]
    masks = np.unique(np.load(a.exp)["used"], axis=0)
    C = Classical(need_model=bool(a.n_gn))
    rng = np.random.default_rng(5)
    dvn = add_noise(dv, float(meta["rms_ref"]), meta["mask"], a.snr, rng)
    V0 = meta["V0"]
    Y, U = [], []
    for i, d in enumerate(dvn):
        e, g = rng.normal(0, a.gain, 64), rng.normal(0, a.gain, 64)
        d = d + (e[None] + g[:, None]) * V0 * meta["mask"]
        u = masks[i % len(masks)]
        Y.append(reref(d, u)[u])
        U.append(u)
    truth = np.stack([C.vox.gas_fraction(array_to_bubbles(b)) * C.inside for b in bub])
    res = dict(snr=a.snr, gain=a.gain, onestep={}, gn={})
    print("one-step Tikhonov (masked, re-referenced)")
    for lam in a.lams:
        g = np.stack([C.gas(C.one_step_masked(Y[i], U[i], lam)) for i in range(len(Y))])
        s = np.array([_score(g[i], truth[i], C.inside) for i in range(len(g))])
        res["onestep"][lam] = dict(mse=float(s[:, 0].mean()), cc=float(s[:, 1].mean()))
        print(f"  lam {lam:7.0e}  MSE {s[:, 0].mean():.3e}  CC {s[:, 1].mean():.3f}", flush=True)
    if a.n_gn:
        print("Gauss-Newton (4 it., masked)")
        for lam in a.gn_lams:
            t = time.time()
            g = np.stack([C.gas(C.gauss_newton_masked(Y[i].astype(float), U[i], lam)) for i in range(a.n_gn)])
            s = np.array([_score(g[i], truth[i], C.inside) for i in range(len(g))])
            res["gn"][lam] = dict(mse=float(s[:, 0].mean()), cc=float(s[:, 1].mean()))
            print(f"  lam {lam:7.0e}  MSE {s[:, 0].mean():.3e}  CC {s[:, 1].mean():.3f}  "
                  f"{(time.time()-t)/len(g):.0f} s/sample", flush=True)
    best = {k: min(v, key=lambda l: v[l]["mse"]) for k, v in res.items() if isinstance(v, dict) and v}
    res["best"] = best
    print("best (min MSE):", best)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
