#!/usr/bin/env python3
"""
exp_eval.py - all reconstruction methods on the measured series of the robot test rig.

Input (experiment.py): series-referenced, drift-corrected difference data per frame, on the usable electrodes,
calibrated to the simulated sensor. Every method gets the same data vector
        y_i = D_i + P_used m_sim
m_sim = mean simulated difference of the phantom distribution (rig_train) - replaces the sphere field that the series
mean reference removed; no labels of the series are used for it.

Ground truth: sphere positions logged by the robot (plate coordinates x, y, h) mapped into the sensor frame with the
geometry calibration (rotation theta, height offset z0). Candidates from the linearised model (calibrate()) are
checked with the full FEM: the logged configurations are simulated on the forward mesh for each candidate
(make_dataset.py --bubbles data/exp/configs_th<theta>_z<z0>.npz --out data/exp/sim_th<theta>_z<z0>) and the
candidate whose simulation correlates best with the measured series is used (fem_check). Independent of all
reconstruction methods. Sphere diameter 25 mm.

    python exp_eval.py --runs tss=runs/rig_tss/best.pt ... --runs-sim tss=runs/tss/best.pt ...
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_G = {}


def _gn_init(lam, n_iter):
    os.environ["OMP_NUM_THREADS"] = "1"
    from classical import Classical
    _G["C"] = Classical()
    _G["lam"], _G["it"] = lam, n_iter


def _gn_one(arg):
    y, used = arg
    t = time.time()
    C = _G["C"]
    g = C.gas(C.gauss_newton_masked(y.astype(float), used, _G["lam"], _G["it"])).astype(np.float32)
    return g, time.time() - t


def truth_volumes(grid, centres, radius=12.5e-3):
    from forward.phantom import Bubble
    w = grid.inside()
    return np.stack([grid.gas_fraction([Bubble(c, radius) for c in cc]) * w for cc in centres]).astype(np.float32)


def calibrate(E, C, thetas=range(0, 360, 6), z0s=range(-30, 31, 6)):
    """Rotation / height offset plate -> sensor: maximise the correlation of the measured series-referenced data
    with the linearised forward model of the logged sphere positions (same mean / detrending)."""
    from experiment import sphere_centres
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1, 1, (6000, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:600] * 12.5e-3
    best = (-2, None, None)
    data = []
    for si in np.unique(E["segment"]):
        ix = np.where(E["segment"] == si)[0]
        u = E["used"][ix[0]]
        P = C.operator(u)
        Jp = P @ C.J
        t = np.arange(len(ix), dtype=float)
        A = np.c_[np.ones_like(t), t - t.mean()]
        data.append((ix, E["dv"][ix][:, u], Jp, A))
    for th in thetas:
        for z0 in z0s:
            ccs = []
            for ix, D, Jp, A in data:
                cent = sphere_centres(E["spheres"][E["frame"][ix]], th, z0)
                X = np.zeros((len(ix), C.J.shape[1]))
                for i, cc in enumerate(cent):
                    idx = C.grid.locate((cc[:, None, :] + pts[None]).reshape(-1, 3))
                    np.add.at(X[i], idx[idx >= 0], 1.0 / len(pts))
                X = X - A @ np.linalg.lstsq(A, X, rcond=None)[0]
                S = -(X @ Jp.T)
                ccs.append((S * D).sum() / np.sqrt((S * S).sum() * (D * D).sum()))
            if np.mean(ccs) > best[0]:
                best = (float(np.mean(ccs)), th, z0)
    return best


def fem_check(E, sim_dir):
    """Measured series data vs FEM simulation of the logged configurations (forward mesh), same referencing:
    correlation and amplitude ratio per segment, residual as equivalent white SNR."""
    import glob
    from experiment import reref
    meta = dict(np.load(Path(sim_dir) / "meta.npz"))
    sh = [np.load(f) for f in sorted(glob.glob(str(Path(sim_dir) / "shard_*.npz")))]
    seed = np.concatenate([d["seed"] for d in sh])
    sdv = np.concatenate([d["dv"] for d in sh])[np.argsort(seed)]
    rms = float(meta["rms_ref"])
    out = []
    for si in np.unique(E["segment"]):
        ix = np.where(E["segment"] == si)[0]
        u, f = E["used"][ix[0]], E["frame"][ix]
        S = np.array([reref(sdv[i], u)[u] for i in f])
        X = E["dv"][ix][:, u]
        t = np.arange(len(f), dtype=float)
        A = np.c_[np.ones_like(t), t - t.mean()]
        S = S - A @ np.linalg.lstsq(A, S, rcond=None)[0]
        amp = float((S * X).sum() / (S * S).sum())
        out.append(dict(segment=int(si), frames=[int(f[0]), int(f[-1])], n=len(f),
                        cc=float((S * X).sum() / np.sqrt((S * S).sum() * (X * X).sum())),
                        cc_frame_median=float(np.median([np.corrcoef(S[j], X[j])[0, 1] for j in range(len(f))])),
                        amp=amp, signal_rel=float(np.sqrt((S ** 2).mean()) / rms),
                        resid_rel=float(np.sqrt(((X / amp - S) ** 2).mean()) / rms)))
    return out, str(meta.get("phantom", ""))


def main():
    import torch
    from classical import Classical
    from common import VoxelGrid, build_sensor, to_matrix
    from evaluate import scores
    from experiment import reref, sphere_centres
    from model import build_model
    from train import LinearRecon, load_dir

    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--exp", default=str(HERE / "data" / "exp" / "dataset1.npz"))
    ap.add_argument("--runs", nargs="*", default=[f"{m}=runs/rig_{m}/best.pt" for m in ("tss", "convnet", "fno", "unet")],
                    help="models adapted to the rig")
    ap.add_argument("--runs-sim", nargs="*", default=[f"{m}=runs/{m}/best.pt" for m in ("tss", "convnet", "fno", "unet")],
                    help="models trained on the general simulation only (no adaptation)")
    ap.add_argument("--mean-field", default=str(HERE / "data" / "rig_train"), help="data for m_sim")
    ap.add_argument("--theta", type=float, default=None, help="calibration; None = best FEM check of data/exp/sim_th*")
    ap.add_argument("--z0", type=float, default=None)
    ap.add_argument("--calibrate-linear", action="store_true", help="estimate theta / z0 with the linearised model")
    ap.add_argument("--lam-os", type=float, default=3e-2)
    ap.add_argument("--lam-gn", type=float, default=3e-2)
    ap.add_argument("--gn-iter", type=int, default=4)
    ap.add_argument("--no-gn", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-examples", type=int, default=12)
    ap.add_argument("--out", default=str(HERE / "results" / "exp"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    E = dict(np.load(a.exp, allow_pickle=True))
    cfg, el, prot = build_sensor()
    grid = VoxelGrid.for_sensor(cfg, el)
    w = grid.inside().astype(np.float32)
    C = Classical(need_model=False)

    # ---------------- geometry calibration and ground truth
    calib = []
    for d in sorted((HERE / "data" / "exp").glob("sim_th*_z*")):
        th, z = d.name[6:].split("_z")
        f, _ = fem_check(E, d)
        calib.append(dict(theta=float(th), z0=float(z), cc=[x["cc"] for x in f], amp=[x["amp"] for x in f],
                          n=[x["n"] for x in f]))
        print(f"FEM check theta {th}, z0 {z}: CC {' / '.join(f'{x:.3f}' for x in calib[-1]['cc'])}", flush=True)
    if a.theta is None and calib and not a.calibrate_linear:
        best = max(calib, key=lambda c: np.average(c["cc"], weights=c["n"]))
        a.theta, a.z0 = best["theta"], best["z0"]
        print(f"calibration (best FEM check): theta {a.theta:g} deg, z0 {a.z0:+g} mm", flush=True)
    if a.theta is None:
        t = time.time()
        cc, a.theta, a.z0 = calibrate(E, C)
        cc2, a.theta, a.z0 = calibrate(E, C, np.arange(a.theta - 5, a.theta + 5.1, 1), np.arange(a.z0 - 5, a.z0 + 5.1, 1))
        print(f"calibration: theta {a.theta:.0f} deg, z0 {a.z0:+.0f} mm, CC {cc2:.3f} ({time.time()-t:.0f} s)", flush=True)
    cent = sphere_centres(E["spheres"][E["frame"]], a.theta, a.z0)
    truth = truth_volumes(grid, cent)
    n = len(truth)

    # ---------------- common input
    meta_mf, dv_mf, _ = load_dir(a.mean_field)
    m_sim = dv_mf.mean(0)
    Y = np.stack([E["dv"][i] + reref(m_sim, E["used"][i]) for i in range(n)]).astype(np.float32)
    used = E["used"]
    print(f"{n} frames, segments {np.bincount(E['segment']).tolist()}, |m_sim| / |D| = "
          f"{np.linalg.norm(reref(m_sim, used[-1])[used[-1]]) / np.median([np.linalg.norm(E['dv'][i][used[i]]) for i in range(n)]):.2f}",
          flush=True)

    preds, times, info = {}, {}, {}
    for tag, specs in (("rig", a.runs), ("sim", a.runs_sim)):
        for spec in specs:
            name, path = spec.split("=")
            p = HERE / path
            if not p.exists():
                print(f"  skip {name} ({tag}): {p} not found")
                continue
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m = build_model(ck["model"], out_shape=tuple(ck["model_kw"]["out_shape"]))
            m.load_state_dict(ck["state"])
            m.eval()
            rec = LinearRecon({"pattern": "64N", "measurement": "single", "diameter": 124.0}, ck["nxy"], ck["nz"],
                              ck["lam"]) if ck.get("input_kind") == "recon" else None
            t = time.time()
            x = np.stack([rec(y) for y in Y]) if rec else Y / ck["rms_ref"]
            x = torch.from_numpy(x / ck["x_scale"]).float()
            with torch.no_grad():
                pr = torch.cat([m(x[i:i + 32]) for i in range(0, n, 32)]).numpy() * w
            key = name if tag == "rig" else f"{name}_sim"
            preds[key], times[key] = pr, (time.time() - t) / n
            info[key] = dict(epoch=ck["epoch"], val_cc=ck["val"]["val_cc"], rig=bool(ck.get("rig", False)))
            print(f"  {key}: {ck['model']} epoch {ck['epoch']}", flush=True)

    t = time.time()
    preds["onestep"] = np.stack([C.gas(C.one_step_masked(Y[i][used[i]], used[i], a.lam_os)) for i in range(n)]).astype(np.float32)
    times["onestep"] = (time.time() - t) / n
    if not a.no_gn:
        cache = out / f"gn_cache_lam{a.lam_gn:g}_it{a.gn_iter}_th{a.theta:g}.npz"
        if cache.exists():
            c = np.load(cache)
            preds["gn"], times["gn"] = c["pred"], float(c["sec"])
        else:
            t = time.time()
            with Pool(a.workers, initializer=_gn_init, initargs=(a.lam_gn, a.gn_iter)) as pool:
                r = pool.map(_gn_one, [(Y[i][used[i]], used[i]) for i in range(n)], chunksize=1)
            preds["gn"] = np.stack([g for g, _ in r])
            times["gn"] = float(np.mean([s for _, s in r]))
            np.savez_compressed(cache, pred=preds["gn"], sec=times["gn"])
            print(f"  GN: {time.time()-t:.0f} s wall", flush=True)

    fem = None
    d = HERE / "data" / "exp" / f"sim_th{a.theta:g}_z{a.z0:g}"
    if d.exists():
        fem, _ = fem_check(E, d)
    res = dict(n=n, theta=a.theta, z0=a.z0, fem=fem, calib=calib, flaky=np.where(E["flaky"])[0].tolist(),
               model_err=E["model_err"].tolist(), imag_ratio=E["imag_ratio"].tolist(),
               stamps=[str(E["stamps"][i]) for i in E["frame"]], lam_os=a.lam_os, lam_gn=a.lam_gn, gn_iter=a.gn_iter,
               frame=E["frame"].tolist(), segment=E["segment"].tolist(),
               n_used=[int(u.sum()) for u in used], n_electrodes=[int(o.sum()) for o in E["ok"]],
               spheres_in_roi=((np.abs(cent[..., 2]) < grid.z1)).sum(1).tolist(),
               true_volume=(truth.reshape(n, -1).sum(1) * grid.voxel_volume * 1e6).tolist(), info=info, methods={})
    for k, p in preds.items():
        s = scores(p, truth, w, grid.voxel_volume)
        res["methods"][k] = dict({q: v.tolist() for q, v in s.items()}, sec_per_sample=times[k])
        print(f"{k:12s} CC {s['cc'].mean():.3f}  (median {np.median(s['cc']):.3f})  RE {s['re'].mean():.3f}  "
              f"MSE {s['mse'].mean():.2e}  vol.err {np.median(s['vol_err'])*100:+.0f} %  {times[k]*1e3:.1f} ms", flush=True)
    json.dump(res, open(out / "metrics.json", "w"))
    ex = np.linspace(0, n - 1, a.n_examples).astype(int)
    np.savez_compressed(out / "examples.npz", idx=ex, frame=E["frame"][ex], centres=cent[ex], truth=truth[ex].astype(np.float16),
                        inside=w, z0=grid.z0, z1=grid.z1, R=grid.R, ring_z=np.array([r.z for r in el.rings]),
                        ok=E["ok"][ex], **{k: p[ex].astype(np.float16) for k, p in preds.items()})
    print(f"-> {out}")


if __name__ == "__main__":
    main()
