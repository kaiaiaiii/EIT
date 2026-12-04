#!/usr/bin/env python3
"""
train.py - train the 3D TSS-ConvNet (or the ConvNet baseline) on data from make_dataset.py.

Per training sample (on the fly):
  - random sensor symmetry (16 rotations x mirror x top/bottom flip) applied to voltages AND bubbles
  - white noise with random SNR in [--snr-min, --snr-max] dB (unlike the paper, which trains noise-free)
  - target = gas fraction on the voxel grid, computed from the (transformed) bubble parameters
Loss: MSE over voxels inside the pipe. Adam, constant LR for --warm epochs, then cosine decay (as in the paper).

Adaptation to the measured data of the test rig (--rig, see experiment.py):
  - random electrode dropout (--drop-el) and the electrode masks of the measurement series (--exp-masks):
    the rig's electrode contacts fail, the affected channels / measurements are zeroed
  - every input re-referenced per channel to the mean of the used electrodes (as the measured data)
  - structured noise: random gain error per measuring electrode and per channel (--gain-noise, relative std)
    on top of the white noise
  - optional start from an existing checkpoint (--init), keeps its input scale

Example
    .venv/bin/python train.py --data data/train --out runs/tss --epochs 40
    .venv/bin/python train.py --data data/train --out runs/convnet --model convnet
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import VoxelGrid, add_noise, all_symmetries, array_to_bubbles, build_sensor, normalise
from experiment import PAIRS, reref
from model import MODELS, build_model, n_params


class LinearRecon:
    """Linear one-step Tikhonov reconstruction on the voxel grid = input of the U-Net post-processing."""

    def __init__(self, meta, nxy, nz, lam):
        from classical import Classical
        C = Classical(str(meta["pattern"]), str(meta["measurement"]), float(meta["diameter"]), nxy, nz,
                      need_model=False)
        self.L, self.mask, self.sw, self.lam = C.linear_matrix(lam), C.mask, C.sw, lam
        self.vidx = np.maximum(C.vidx, 0)
        self.valid = ((C.vidx >= 0) & (C.inside > 0)).astype(np.float32)

    def __call__(self, dv_full):
        """(nE, nM) [V] -> (nz, ny, nx) -ds/sigma_w (gas positive), float32."""
        p = (self.L @ dv_full[self.mask].astype(np.float32)) / self.sw
        return (-p[self.vidx] * self.valid).astype(np.float32)


def load_dir(path):
    path = Path(path)
    meta = dict(np.load(path / "meta.npz"))
    shards = sorted(path.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shard_*.npz in {path}")
    dv, bub = [], []
    for f in shards:
        d = np.load(f)
        dv.append(d["dv"]); bub.append(d["bubbles"])
    return meta, np.concatenate(dv), np.concatenate(bub)


class EITDataset(Dataset):
    def __init__(self, dv, bubbles, meta, grid, x_scale, snr=(40.0, 80.0), symmetries=(), seed=0, fixed=False,
                 recon=None, rig=None):
        self.dv, self.bub, self.grid, self.recon = dv, bubbles, grid, recon
        self.rig = rig            # None or dict(drop=(lo, hi), p_drop, masks (n, nE, nM) bool, p_mask, gain, V0)
        self.mask = meta["mask"].astype(np.float32)
        self.rms_ref = float(meta["rms_ref"])
        self.x_scale, self.snr, self.sym = x_scale, snr, list(symmetries)
        self.inside = grid.inside().astype(np.float32)
        self.seed, self.fixed, self.epoch = seed, fixed, 0

    def __len__(self):
        return len(self.dv)

    def __getitem__(self, i):
        # fixed=True: identical noise every epoch (validation); else new noise / symmetry each epoch
        rng = np.random.default_rng((self.seed, i) if self.fixed else (self.seed, self.epoch, i))
        dv, b = self.dv[i], self.bub[i]
        if self.sym:
            S = self.sym[rng.integers(len(self.sym))]
            dv, b = S.voltages(dv), S.bubbles(b)
        snr = rng.uniform(*self.snr)
        dv = add_noise(dv, self.rms_ref, self.mask, snr, rng)
        if self.rig is not None:
            dv = self.rig_input(dv, rng)
        x = (self.recon(dv) if self.recon else normalise(dv, self.rms_ref)) / self.x_scale
        y = (self.grid.gas_fraction(array_to_bubbles(b)) * self.inside).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


    def rig_input(self, dv, rng):
        r, base = self.rig, self.mask > 0
        if r["gain"] > 0:                         # gain errors of measuring electrodes and of channels
            e, g = rng.normal(0, r["gain"], dv.shape[1]), rng.normal(0, r["gain"], dv.shape[0])
            dv = dv + (e[None, :] + g[:, None]) * r["V0"] * base
        used = base
        u = rng.uniform()
        if r["masks"] is not None and u < r["p_mask"]:
            used = r["masks"][rng.integers(len(r["masks"]))]
        elif u < r["p_mask"] + r["p_drop"]:
            ok = np.ones(dv.shape[1], bool)
            n = int(rng.integers(r["drop"][0], r["drop"][1] + 1))
            if rng.uniform() < 0.5:               # neighbouring electrodes (one rack / cable) ...
                e0 = rng.integers(dv.shape[1])
                ring = np.where(np.r_[np.zeros(32), np.ones(16), 2 * np.ones(16)] == (0 if e0 < 32 else 1 if e0 < 48 else 2))[0]
                j = int(np.where(ring == e0)[0][0])
                ok[ring[(j + np.arange(min(n, len(ring) // 2))) % len(ring)]] = False
            else:                                 # ... or scattered
                ok[rng.choice(dv.shape[1], n, replace=False)] = False
            used = base & ok[None, :] & ok[PAIRS].all(1)[:, None]
        return reref(dv, used).astype(np.float32)


def metrics(pred, true, w):
    """MSE, relative error, correlation (paper Sec. 2.4) per sample, voxels weighted by inside fraction."""
    pred, true = pred * w, true * w
    B = pred.shape[0]
    p, t, ww = pred.reshape(B, -1), true.reshape(B, -1), w.reshape(1, -1).expand(B, -1)
    mse = ((p - t) ** 2 * ww).sum(1) / ww.sum(1)
    re = (p - t).norm(dim=1) / t.norm(dim=1).clamp_min(1e-12)
    pm = p - (p * ww).sum(1, keepdim=True) / ww.sum(1, keepdim=True)
    tm = t - (t * ww).sum(1, keepdim=True) / ww.sum(1, keepdim=True)
    cc = (pm * tm * ww).sum(1) / ((pm ** 2 * ww).sum(1).sqrt() * (tm ** 2 * ww).sum(1).sqrt()).clamp_min(1e-12)
    return mse, re, cc


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", default="data/train")
    ap.add_argument("--out", default="runs/tss")
    ap.add_argument("--model", default="tss", choices=list(MODELS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warm", type=int, default=3, help="epochs with constant LR before cosine decay")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--wd", type=float, default=1e-5, help="weight decay")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--snr-min", type=float, default=40.0)
    ap.add_argument("--snr-max", type=float, default=80.0)
    ap.add_argument("--no-aug", action="store_true", help="no symmetry augmentation")
    ap.add_argument("--nxy", type=int, default=32)
    ap.add_argument("--nz", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3, help="data loader processes")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N samples (debugging)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam", type=float, default=1e-2, help="Tikhonov lambda of the linear U-Net input")
    ap.add_argument("--rig", action="store_true", help="adaptation to the measured rig data (see module doc)")
    ap.add_argument("--drop-el", type=int, nargs=2, default=[1, 16], help="number of dropped electrodes")
    ap.add_argument("--p-drop", type=float, default=0.5, help="probability of random electrode dropout")
    ap.add_argument("--exp-masks", default="", help="npz with 'used' (n, nE, nM): electrode masks of the series")
    ap.add_argument("--p-mask", type=float, default=0.3, help="probability of using one of --exp-masks")
    ap.add_argument("--gain-noise", type=float, default=0.0, help="rel. std of electrode / channel gain errors")
    ap.add_argument("--init", default="", help="start from this checkpoint (same model type)")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    meta, dv, bub = load_dir(a.data)
    if a.limit:
        dv, bub = dv[:a.limit], bub[:a.limit]
    cfg, el, prot = build_sensor(str(meta["pattern"]), str(meta["measurement"]), float(meta["diameter"]))
    grid = VoxelGrid.for_sensor(cfg, el, a.nxy, a.nz)
    rms_ref = float(meta["rms_ref"])
    kind = getattr(MODELS[a.model], "input_kind", "voltage")
    recon = LinearRecon(meta, a.nxy, a.nz, a.lam) if kind == "recon" else None
    rig = None
    if a.rig:
        masks = None
        if a.exp_masks:
            masks = np.unique(np.load(a.exp_masks)["used"], axis=0)
        rig = dict(drop=tuple(a.drop_el), p_drop=a.p_drop, masks=masks, p_mask=a.p_mask if masks is not None else 0.0,
                   gain=a.gain_noise, V0=np.asarray(meta["V0"], np.float32) if "V0" in meta else None)
        if a.gain_noise and rig["V0"] is None:
            raise ValueError("--gain-noise needs V0 in meta.npz (make_dataset.py of this version)")
    ck0 = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None
    if ck0 is not None:
        x_scale = float(ck0["x_scale"])
        if kind == "recon" and abs(ck0["lam"] - a.lam) > 0:
            raise ValueError(f"--lam {a.lam} differs from the checkpoint's {ck0['lam']}")
    elif recon:
        xs = np.stack([recon(d) for d in dv[:200]])
        x_scale = float(np.sqrt((xs ** 2).sum() / (recon.valid.sum() * len(xs))))
    else:
        x_scale = float(np.sqrt(np.mean((dv[:, meta["mask"]] / rms_ref) ** 2)))   # global input scale
    syms = [] if a.no_aug or str(meta["measurement"]) != "single" else all_symmetries(el, prot.exc)

    perm = np.random.default_rng(a.seed).permutation(len(dv))
    n_val = max(1, int(a.val_frac * len(dv)))
    iv, it = perm[:n_val], perm[n_val:]
    ds_tr = EITDataset(dv[it], bub[it], meta, grid, x_scale, (a.snr_min, a.snr_max), syms, a.seed, recon=recon,
                       rig=rig)
    ds_va = EITDataset(dv[iv], bub[iv], meta, grid, x_scale, (a.snr_min, a.snr_max), (), a.seed + 1, fixed=True,
                       recon=recon, rig=rig)
    kw = dict(num_workers=a.workers, persistent_workers=False) if a.workers else {}
    dl_va = DataLoader(ds_va, a.batch, shuffle=False, **kw)

    model_kw = dict(out_shape=grid.shape)
    model = build_model(a.model, **model_kw)
    if ck0 is not None:
        if ck0["model"] != a.model:
            raise ValueError(f"--init is a {ck0['model']} checkpoint, not {a.model}")
        model.load_state_dict(ck0["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = int(np.ceil(len(ds_tr) / a.batch))
    warm, total = a.warm * steps_per_epoch, a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 if s < warm else
                                              (a.lr_min + 0.5 * (a.lr - a.lr_min) *
                                               (1 + np.cos(np.pi * (s - warm) / max(1, total - warm)))) / a.lr)
    w_in = torch.from_numpy(ds_tr.inside)
    print(f"{a.model}: {n_params(model)/1e6:.2f} M parameters | train {len(ds_tr)}, val {len(ds_va)} | "
          f"voxels {grid.shape} ({grid.dxy*1e3:.1f} x {grid.dxy*1e3:.1f} x {grid.dz*1e3:.1f} mm) | "
          f"{len(syms)} symmetries | x_scale {x_scale:.3g}", flush=True)

    ckpt_info = dict(model=a.model, input_kind=kind, lam=a.lam, model_kw=dict(out_shape=list(grid.shape)), x_scale=x_scale, rms_ref=rms_ref,
                     pattern=str(meta["pattern"]), measurement=str(meta["measurement"]),
                     diameter=float(meta["diameter"]), nxy=a.nxy, nz=a.nz, train_mesh=str(meta["mesh"]),
                     args=vars(a), rig=bool(a.rig), init=a.init)
    best, log = np.inf, []
    for ep in range(a.epochs):
        t0 = time.time()
        ds_tr.epoch = ep
        dl_tr = DataLoader(ds_tr, a.batch, shuffle=True, drop_last=True, **kw)
        model.train()
        tr_loss = 0.0
        for x, y in dl_tr:
            pred = model(x)
            loss = (((pred - y) ** 2) * w_in).mean() / w_in.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tr_loss += loss.item() * len(x)
        tr_loss /= len(dl_tr) * a.batch

        model.eval()
        m = [[], [], []]
        with torch.no_grad():
            for x, y in dl_va:
                for k, v in enumerate(metrics(model(x), y, w_in)):
                    m[k].append(v)
        mse, re, cc = (torch.cat(v).mean().item() for v in m)
        log.append(dict(epoch=ep + 1, train_mse=tr_loss, val_mse=mse, val_re=re, val_cc=cc,
                        lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        flag = ""
        if mse < best:
            best, flag = mse, " *"
            torch.save(dict(state=model.state_dict(), **ckpt_info, epoch=ep + 1, val=log[-1]), out / "best.pt")
        torch.save(dict(state=model.state_dict(), **ckpt_info, epoch=ep + 1, val=log[-1]), out / "last.pt")
        json.dump(log, open(out / "log.json", "w"), indent=1)
        print(f"epoch {ep+1:3d}/{a.epochs}  train MSE {tr_loss:.2e}  val MSE {mse:.2e}  RE {re:.3f}  CC {cc:.3f}  "
              f"lr {log[-1]['lr']:.1e}  {log[-1]['sec']:.0f} s{flag}", flush=True)
    print(f"best val MSE {best:.3e} -> {out/'best.pt'}")


if __name__ == "__main__":
    main()
