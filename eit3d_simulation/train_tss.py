#!/usr/bin/env python3
"""
train_tss.py - train the 3D TSS-ConvNet on data from make_dataset.py.

Per training sample (drawn anew every epoch):
  - random sensor symmetry valid for the protocol (learned/symmetry.py), applied to voltages AND bubbles
  - white noise with random SNR in [--snr-min, --snr-max] dB (paper: trained noise-free)
  - target = gas fraction on the voxel grid, computed exactly from the (transformed) bubbles
Loss: MSE over voxels, weighted by their inside-pipe fraction (paper Eq. 17).
Optimiser: AdamW, constant LR for --warm epochs, then cosine decay to --lr-min (paper Sec. 2.4).
Validation: --val directory, or a random --val-frac split; fixed noise; metrics MSE, RE, CC
(paper Sec. 2.4). best.pt = lowest validation MSE.

    python train_tss.py --data data/64N3D/train --val data/64N3D/val --out runs/tss_64N3D
    python train_tss.py --data ../rekon/data/train --out runs/tss_64N      # rekon data (64N) work too
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from learned.data import EITDataset, load_dir, sensor_from_meta
from learned.symmetry import all_symmetries
from learned.tss import TSSConvNet3D, n_params
from learned.voxels import VoxelGrid


def metrics(pred, true, w):
    """Per sample: MSE, relative error ||p - t|| / ||t||, correlation coefficient; voxels weighted by w."""
    B = pred.shape[0]
    p, t = pred.reshape(B, -1), true.reshape(B, -1)
    ww = w.reshape(1, -1).expand(B, -1)
    mse = ((p - t) ** 2 * ww).sum(1) / ww.sum(1)
    re = ((p - t) * ww.sqrt()).norm(dim=1) / (t * ww.sqrt()).norm(dim=1).clamp_min(1e-12)
    pm = p - (p * ww).sum(1, keepdim=True) / ww.sum(1, keepdim=True)
    tm = t - (t * ww).sum(1, keepdim=True) / ww.sum(1, keepdim=True)
    cc = (pm * tm * ww).sum(1) / ((pm ** 2 * ww).sum(1).sqrt() * (tm ** 2 * ww).sum(1).sqrt()).clamp_min(1e-12)
    return mse, re, cc


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", required=True, help="training directory (make_dataset.py)")
    ap.add_argument("--val", help="validation directory; else --val-frac of --data")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--out", default="runs/tss")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--warm", type=int, default=5, help="epochs with constant LR before cosine decay")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--wd", type=float, default=1e-5, help="AdamW weight decay")
    ap.add_argument("--snr-min", type=float, default=40.0)
    ap.add_argument("--snr-max", type=float, default=80.0)
    ap.add_argument("--no-aug", action="store_true", help="no symmetry augmentation")
    ap.add_argument("--nxy", type=int, default=32)
    ap.add_argument("--nz", type=int, default=32)
    ap.add_argument("--mode", default="reim", choices=["reim", "ampphase"], help="spectral convolution")
    ap.add_argument("--width", type=float, default=1.0, help="multiply all channel numbers")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3, help="data loader processes")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N samples (debugging)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    meta, dv, bub = load_dir(a.data, a.limit)
    cfg, el, prot = sensor_from_meta(meta)
    grid = VoxelGrid.for_sensor(cfg, el, a.nxy, a.nz)
    rms_ref, mask = float(meta["rms_ref"]), prot.mask
    x_scale = float(np.sqrt(np.mean((dv[:, mask] / rms_ref) ** 2)))       # global input scale
    syms = [] if a.no_aug else all_symmetries(el, prot)

    if a.val:
        meta_v, dv_v, bub_v = load_dir(a.val)
        if not np.array_equal(meta_v["mask"], mask):
            raise ValueError("validation data use a different protocol")
        dv_t, bub_t = dv, bub
    else:
        perm = np.random.default_rng(a.seed).permutation(len(dv))
        n_val = max(1, int(a.val_frac * len(dv)))
        dv_v, bub_v, dv_t, bub_t = dv[perm[:n_val]], bub[perm[:n_val]], dv[perm[n_val:]], bub[perm[n_val:]]
    snr = (a.snr_min, a.snr_max)
    ds_tr = EITDataset(dv_t, bub_t, mask, rms_ref, grid, x_scale, snr, syms, a.seed)
    ds_va = EITDataset(dv_v, bub_v, mask, rms_ref, grid, x_scale, snr, (), a.seed + 1, fixed=True)
    kw = dict(num_workers=a.workers) if a.workers else {}
    dl_va = DataLoader(ds_va, a.batch, shuffle=False, **kw)

    W = lambda c: max(4, int(round(c * a.width)))   # noqa: E731
    model_kw = dict(in_shape=mask.shape, out_shape=grid.shape, mask=mask.astype(np.float32),
                    inside=grid.inside().astype(np.float32), mode=a.mode,
                    stem=tuple(W(c) for c in (32, 32, 64)),
                    enc=tuple((W(c), r, s) for c, r, s in ((64, 0.9, 1), (128, 1.0, 0.5), (64, 1.0, 1), (128, 0.9, 1))),
                    lift_ch=W(32), latent_ch=W(32),
                    dec=tuple((W(c), r, s) for c, r, s in ((48, 0.9, 2), (32, 0.9, 2), (16, 1.0, 2))))
    model = TSSConvNet3D(**model_kw)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = max(1, len(ds_tr) // a.batch)
    warm, total = a.warm * steps, a.epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 1.0 if s < warm else
        (a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm)))) / a.lr)
    w_in = torch.from_numpy(ds_tr.inside)
    print(f"TSS-ConvNet ({a.mode}): {n_params(model)/1e6:.2f} M parameters | protocol '{prot.pattern}' "
          f"{mask.shape[0]} x {mask.shape[1]} ({prot.n_data} used) | train {len(ds_tr)}, val {len(ds_va)} | "
          f"voxels {grid.shape} ({grid.dxy*1e3:.1f} x {grid.dxy*1e3:.1f} x {grid.dz*1e3:.1f} mm) | "
          f"{len(syms)} symmetries | x_scale {x_scale:.3g}", flush=True)

    info = dict(model_kw=model_kw, x_scale=x_scale, rms_ref=rms_ref, pattern=prot.pattern,
                measurement=prot.measurement, I=prot.I, amp=prot.amp, mask=mask, diameter=float(meta["diameter"]),
                grid=dict(R=grid.R, z0=grid.z0, z1=grid.z1, nxy=grid.nxy, nz=grid.nz),
                train_mesh=str(meta["mesh"]), args=vars(a))
    best, log = np.inf, []
    for ep in range(a.epochs):
        t0 = time.time()
        ds_tr.epoch = ep
        dl_tr = DataLoader(ds_tr, a.batch, shuffle=True, drop_last=True, **kw)
        model.train()
        tr, nb = 0.0, 0
        for x, y in dl_tr:
            loss = (((model(x) - y) ** 2) * w_in).mean() / w_in.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tr, nb = tr + loss.item(), nb + 1
        tr /= max(nb, 1)
        model.eval()
        m = [[], [], []]
        with torch.no_grad():
            for x, y in dl_va:
                for k, v in enumerate(metrics(model(x), y, w_in)):
                    m[k].append(v)
        mse, re, cc = (torch.cat(v).mean().item() for v in m)
        log.append(dict(epoch=ep + 1, train_mse=tr, val_mse=mse, val_re=re, val_cc=cc,
                        lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        flag = ""
        ck = dict(state=model.state_dict(), **info, epoch=ep + 1, val=log[-1])
        if mse < best:
            best, flag = mse, " *"
            torch.save(ck, out / "best.pt")
        torch.save(ck, out / "last.pt")
        json.dump(log, open(out / "log.json", "w"), indent=1)
        print(f"epoch {ep+1:3d}/{a.epochs}  train MSE {tr:.2e}  val MSE {mse:.2e}  RE {re:.3f}  CC {cc:.3f}  "
              f"lr {log[-1]['lr']:.1e}  {log[-1]['sec']:.0f} s{flag}", flush=True)
    print(f"best val MSE {best:.3e} -> {out/'best.pt'}")


if __name__ == "__main__":
    main()
