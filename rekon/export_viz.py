#!/usr/bin/env python3
"""
export_viz.py - results/compare/{metrics.json, examples.npz} -> compact JSON for the comparison web page.

    python export_viz.py --src results/compare --out results/compare/web
writes compare.json (metrics per sample) and examples.json (volumes as base64 uint8, gas fraction * 255).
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
    ap.add_argument("--src", default="results/compare")
    ap.add_argument("--out", default="results/compare/web")
    ap.add_argument("--runs", default="runs", help="training logs runs/<name>/log.json")
    ap.add_argument("--preview", action="store_true", help="mark the data as a smoke-test preview")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = json.load(open(src / "metrics.json"))
    methods = [k for k in ORDER if k in m["methods"]]
    r = lambda v, d=4: [None if not np.isfinite(x) else round(float(x), d) for x in v]   # noqa: E731
    comp = dict({k: m.get(k, 0) for k in ("n", "mesh", "snr", "lam_os", "lam_gn", "gn_iter", "gn_n")},
                methods=[dict(id=k, label=LABEL[k]) for k in methods],
                samples=dict(n_bubbles=m["n_bubbles"], r_min_rel=r(m["r_min_rel"], 3), d_min_mm=r(m["d_min_mm"], 1),
                             true_volume=r(m["true_volume"], 2)),
                metrics={k: {snr: dict(cc=r(d["cc"]), re=r(d["re"]), mse=r(d["mse"], 7), vol_err=r(d["vol_err"]),
                                       sec=round(d["sec_per_sample"], 4))
                             for snr, d in m["methods"][k].items()} for k in methods},
                training={}, preview=a.preview)
    for k in ("tss", "convnet", "fno", "unet"):
        f = Path(a.runs) / k / "log.json"
        if f.exists():
            comp["training"][k] = [dict(e=x["epoch"], tr=round(x["train_mse"], 7), va=round(x["val_mse"], 7),
                                        cc=round(x["val_cc"], 4)) for x in json.load(open(f))]
    json.dump(comp, open(out / "compare.json", "w"), separators=(",", ":"))
    # same data as scripts, so index.html also works when opened from disk (file:// blocks fetch)
    (out / "compare.js").write_text("window.COMPARE=" + json.dumps(comp, separators=(",", ":")) + ";")

    e = np.load(src / "examples.npz")
    enc = lambda v: base64.b64encode(np.clip(np.nan_to_num(v.astype(np.float32)) * 255 + 0.5, 0, 255)  # noqa: E731
                                     .astype(np.uint8).tobytes()).decode()
    ex = dict(shape=list(e["truth"].shape[1:]), R=float(e["R"]) * 1e3, z0=float(e["z0"]) * 1e3, z1=float(e["z1"]) * 1e3,
              ring_z=(e["ring_z"] * 1e3).round(1).tolist(), idx=e["idx"].tolist(), inside=enc(e["inside"]),
              bubbles=[[[round(float(v) * 1e3, 1) for v in b] for b in bb if np.isfinite(b[3])] for bb in e["bubbles"]],
              vol={})
    for i in range(len(e["idx"])):
        d = {"truth": enc(e["truth"][i])}
        for k in methods:
            for snr in m["snr"]:
                key = f"{k}_{int(snr)}"
                if key in e.files:
                    d[key] = enc(e[key][i])
        ex["vol"][str(i)] = d
    json.dump(ex, open(out / "examples.json", "w"), separators=(",", ":"))
    (out / "examples.js").write_text("window.EXAMPLES=" + json.dumps(ex, separators=(",", ":")) + ";")
    print(f"-> {out}: compare.json {(out/'compare.json').stat().st_size/1e3:.0f} kB, "
          f"examples.json {(out/'examples.json').stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
