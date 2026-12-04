#!/usr/bin/env python3
"""
export_exp.py - results/exp/{metrics.json, examples.npz} -> exp.js for the comparison page (window.EXP).

    python export_exp.py --src results/exp --out results/compare/web
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

LABEL = {"tss": "TSS-ConvNet", "convnet": "CNN", "fno": "FNO", "unet": "U-Net post-proc.", "gn": "GN + Tikhonov",
         "onestep": "One-step Tikhonov"}
ORDER = ["tss", "convnet", "fno", "unet", "gn", "onestep"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/exp")
    ap.add_argument("--out", default="results/compare/web")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tune", default="results/exp/tune_rig.json")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    m = json.load(open(src / "metrics.json"))
    r = lambda v, d=4: [None if v_ is None or not np.isfinite(v_) else round(float(v_), d) for v_ in v]  # noqa: E731
    methods = []
    for k in ORDER:
        if k in m["methods"]:
            methods.append(dict(id=k, label=LABEL[k], group="classic" if k in ("gn", "onestep") else "rig"))
        if f"{k}_sim" in m["methods"]:
            methods.append(dict(id=f"{k}_sim", base=k, label=LABEL[k], group="sim"))
    keep = ("n", "theta", "z0", "lam_os", "lam_gn", "gn_iter", "fem", "calib", "flaky", "model_err", "imag_ratio", "frame",
            "segment", "n_used", "n_electrodes", "spheres_in_roi", "stamps", "info")
    ex = dict({k: m[k] for k in keep if k in m}, methods=methods,
              metrics={k["id"]: dict(cc=r(m["methods"][k["id"]]["cc"]), re=r(m["methods"][k["id"]]["re"]),
                                     mse=r(m["methods"][k["id"]]["mse"], 7), vol_err=r(m["methods"][k["id"]]["vol_err"]),
                                     sec=round(m["methods"][k["id"]]["sec_per_sample"], 4)) for k in methods},
              true_volume=r(m["true_volume"], 2), training={})
    if Path(a.tune).exists():
        ex["tune"] = json.load(open(a.tune))
    for k in ("tss", "convnet", "fno", "unet"):
        f = Path(a.runs) / f"rig_{k}" / "log.json"
        if f.exists():
            ex["training"][k] = [dict(e=x["epoch"], cc=round(x["val_cc"], 4)) for x in json.load(open(f))]
    e = np.load(src / "examples.npz")
    enc = lambda v: base64.b64encode(np.clip(np.nan_to_num(v.astype(np.float32)) * 255 + 0.5, 0, 255)  # noqa: E731
                                     .astype(np.uint8).tobytes()).decode()
    ex["ex"] = dict(shape=list(e["truth"].shape[1:]), R=float(e["R"]) * 1e3, z0=float(e["z0"]) * 1e3,
                    z1=float(e["z1"]) * 1e3, ring_z=(e["ring_z"] * 1e3).round(1).tolist(), idx=e["idx"].tolist(),
                    frame=e["frame"].tolist(), inside=enc(e["inside"]),
                    centres=(e["centres"] * 1e3).round(1).tolist(), ok=e["ok"].astype(int).tolist(),
                    vol={str(i): dict({"truth": enc(e["truth"][i])},
                                      **{k["id"]: enc(e[k["id"]][i]) for k in methods if k["id"] in e.files})
                         for i in range(len(e["idx"]))})
    (out / "exp.js").write_text("window.EXP=" + json.dumps(ex, separators=(",", ":")) + ";")
    print(f"-> {out/'exp.js'} {(out/'exp.js').stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
