#!/usr/bin/env python3
"""
evaluate.py - compare learned and classical 3D EIT reconstructions on the same noisy test data.

Methods
    tss       TSS-ConvNet (voltages -> volume)                         runs/tss/best.pt
    convnet   plain CNN (conv + max-pool encoder, same decoder as TSS)  runs/convnet/best.pt
    fno       Fourier Neural Operator (voltages -> volume)             runs/fno/best.pt
    unet      U-Net post-processing of the linear Tikhonov image       runs/unet/best.pt
    gn        Gauss-Newton + Tikhonov prior, 4 it., sigma <= sigma_w   (classical.py)
    onestep   linear one-step Tikhonov (= U-Net input, reference)

Test data should come from a DIFFERENT (finer) FEM mesh than training and the classical model
(make_dataset.py --mesh forward), noise is drawn once per SNR and shared by all methods.
Gas fractions on the 32^3 voxel grid; metrics weighted by the inside-pipe fraction of each voxel.

    python evaluate.py --test data/test --snr 60 40 --out results/compare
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


def _gn_init(meta, lam, n_iter):
    os.environ["OMP_NUM_THREADS"] = "1"
    from classical import Classical
    _G["C"] = Classical(str(meta["pattern"]), str(meta["measurement"]), float(meta["diameter"]))
    _G["lam"], _G["it"] = lam, n_iter


def _gn_one(dv):
    t = time.time()
    C = _G["C"]
    g = C.gas(C.gauss_newton(dv, _G["lam"], _G["it"])).astype(np.float32)
    return g, time.time() - t


def scores(pred, true, w, vv):
    p, t = pred * w, true * w
    B = len(p)
    p, t = p.reshape(B, -1), t.reshape(B, -1)
    ww = np.broadcast_to(w.reshape(1, -1), p.shape)
    mse = ((p - t) ** 2 * ww).sum(1) / ww.sum(1)
    re = np.linalg.norm(p - t, axis=1) / np.maximum(np.linalg.norm(t, axis=1), 1e-12)
    pm = p - (p * ww).sum(1, keepdims=True) / ww.sum(1, keepdims=True)
    tm = t - (t * ww).sum(1, keepdims=True) / ww.sum(1, keepdims=True)
    cc = (pm * tm * ww).sum(1) / np.sqrt((pm ** 2 * ww).sum(1) * (tm ** 2 * ww).sum(1) + 1e-30)
    vol_p, vol_t = p.sum(1) * vv, t.sum(1) * vv
    return dict(mse=mse, re=re, cc=cc, vol_err=(vol_p - vol_t) / np.maximum(vol_t, 1e-12),
                vol_pred=vol_p * 1e6, vol_true=vol_t * 1e6)


def main():
    import torch
    from classical import Classical
    from common import VoxelGrid, add_noise, array_to_bubbles, build_sensor, normalise
    from model import build_model
    from train import LinearRecon, load_dir

    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--test", default=str(HERE / "data" / "test"))
    ap.add_argument("--runs", nargs="*", default=["tss=runs/tss/best.pt", "convnet=runs/convnet/best.pt",
                                                  "fno=runs/fno/best.pt", "unet=runs/unet/best.pt"])
    ap.add_argument("--snr", type=float, nargs="+", default=[60.0, 40.0])
    ap.add_argument("--lam-os", default="60:3e-4,40:3e-2",
                    help="lambda one-step Tikhonov per SNR 'snr:lam,...' (tuned with classical.py on data/val)")
    ap.add_argument("--lam-gn", default="60:1e-3,40:3e-2", help="lambda Gauss-Newton Tikhonov per SNR")
    ap.add_argument("--gn-iter", type=int, default=4)
    ap.add_argument("--n", type=int, default=0, help="use only the first N test samples")
    ap.add_argument("--no-gn", action="store_true")
    ap.add_argument("--gn-n", type=int, default=60, help="Gauss-Newton only on the first N test samples (slow)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--n-examples", type=int, default=10)
    ap.add_argument("--out", default=str(HERE / "results" / "compare"))
    a = ap.parse_args()
    lam_of = lambda spec: {float(k): float(v) for k, v in (x.split(":") for x in spec.split(","))}  # noqa: E731
    lam_os, lam_gn = lam_of(a.lam_os), lam_of(a.lam_gn)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    meta, dv, bub = load_dir(a.test)
    if a.n:
        dv, bub = dv[:a.n], bub[:a.n]
    cfg, el, prot = build_sensor(str(meta["pattern"]), str(meta["measurement"]), float(meta["diameter"]))
    grid = VoxelGrid.for_sensor(cfg, el)
    w = grid.inside().astype(np.float32)
    rms_ref = float(meta["rms_ref"])
    truth = np.stack([grid.gas_fraction(array_to_bubbles(b)) * w for b in bub]).astype(np.float32)
    C = Classical(str(meta["pattern"]), str(meta["measurement"]), float(meta["diameter"]), need_model=False)
    print(f"test: {len(dv)} samples from mesh '{meta['mesh']}' | voxels {grid.shape}", flush=True)

    nets = {}
    for spec in a.runs:
        name, path = spec.split("=")
        p = HERE / path
        if not p.exists():
            print(f"  skip {name}: {p} not found")
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = build_model(ck["model"], out_shape=tuple(ck["model_kw"]["out_shape"]))
        m.load_state_dict(ck["state"]); m.eval()
        rec = LinearRecon(meta, ck["nxy"], ck["nz"], ck["lam"]) if ck.get("input_kind") == "recon" else None
        nets[name] = (m, rec, ck)
        print(f"  {name}: {ck['model']} epoch {ck['epoch']}, val CC {ck['val']['val_cc']:.3f}")

    # sample description for the per-sample analysis
    nb = np.isfinite(bub[:, :, 3]).sum(1)
    rad = np.array([np.nanmin(np.hypot(b[:, 0], b[:, 1]) / cfg.radius) for b in bub])
    dmin = np.array([np.nanmin(2 * b[:, 3]) * 1e3 for b in bub])
    res = dict(n=len(dv), mesh=str(meta["mesh"]), snr=a.snr, lam_os={str(int(k)): v for k, v in lam_os.items()},
               lam_gn={str(int(k)): v for k, v in lam_gn.items()}, gn_iter=a.gn_iter, gn_n=0 if a.no_gn else min(a.gn_n, len(dv)),
               n_bubbles=nb.tolist(), r_min_rel=rad.tolist(), d_min_mm=dmin.tolist(),
               true_volume=(truth.reshape(len(dv), -1).sum(1) * grid.voxel_volume * 1e6).tolist(), methods={})
    examples = {}
    n_ex_pool = min(len(dv), a.gn_n) if not a.no_gn else len(dv)          # examples where every method ran
    ex_idx = np.linspace(0, n_ex_pool - 1, min(a.n_examples, n_ex_pool)).astype(int)

    for snr in a.snr:
        rng = np.random.default_rng(int(snr * 1000) + 12345)
        dvn = add_noise(dv, rms_ref, meta["mask"], snr, rng)
        preds, times = {}, {}
        for name, (m, rec, ck) in nets.items():
            t = time.time()
            x = np.stack([rec(d) for d in dvn]) if rec else normalise(dvn, rms_ref)
            x = torch.from_numpy(x / ck["x_scale"]).float()
            with torch.no_grad():
                preds[name] = torch.cat([m(x[i:i + 32]) for i in range(0, len(x), 32)]).numpy() * w
            times[name] = (time.time() - t) / len(dv)
        t = time.time()
        preds["onestep"] = C.gas(C.one_step(dvn, lam_os[snr])).astype(np.float32)
        times["onestep"] = (time.time() - t) / len(dv)
        cache = out / f"gn_cache_snr{int(snr)}_lam{lam_gn[snr]:g}_it{a.gn_iter}_n{a.gn_n}.npz"
        if not a.no_gn and cache.exists():                        # GN is slow: reuse earlier runs
            c = np.load(cache)
            preds["gn"], times["gn"] = c["pred"], float(c["sec"])
            print(f"  GN: loaded {cache.name}", flush=True)
        elif not a.no_gn:
            t = time.time()
            with Pool(a.workers, initializer=_gn_init, initargs=(meta, lam_gn[snr], a.gn_iter)) as pool:
                r = pool.map(_gn_one, list(dvn[:a.gn_n]), chunksize=1)
            preds["gn"] = np.stack([g for g, _ in r])
            times["gn"] = float(np.mean([s for _, s in r]))
            np.savez_compressed(cache, pred=preds["gn"], sec=times["gn"])
            print(f"  GN: {time.time()-t:.0f} s wall", flush=True)
        for name, p in preds.items():
            s = scores(p, truth[:len(p)], w, grid.voxel_volume)
            d = res["methods"].setdefault(name, {})
            d[str(int(snr))] = dict({k: v.tolist() for k, v in s.items()}, sec_per_sample=times[name])
            print(f"SNR {snr:4.0f} dB  {name:8s}  MSE {s['mse'].mean():.2e}  RE {s['re'].mean():.3f}  "
                  f"CC {s['cc'].mean():.3f}  vol.err {np.median(s['vol_err'])*100:+.0f} %  "
                  f"{times[name]*1e3:.1f} ms/sample", flush=True)
            if ex_idx.max() < len(p):
                examples[f"{name}_{int(snr)}"] = p[ex_idx].astype(np.float16)
    examples["truth"] = truth[ex_idx].astype(np.float16)
    np.savez_compressed(out / "examples.npz", idx=ex_idx, bubbles=bub[ex_idx], inside=w, z0=grid.z0, z1=grid.z1,
                        R=grid.R, ring_z=np.array([r.z for r in el.rings]), **examples)
    json.dump(res, open(out / "metrics.json", "w"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
