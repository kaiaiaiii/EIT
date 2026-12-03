#!/usr/bin/env python3
"""
analyze_patterns.py - compare excitation patterns (2D vs. 3D) by their linearised sensitivity.

For every pattern the Jacobian J (data x prism parameters) is computed at homogeneous water
(adjoint method, backward/jacobian.py) and whitened with ONE absolute noise level for all patterns:
    sigma_n = rms(V_ref of the reference pattern) * 10^(-SNR/20)
(same hardware noise for every pattern - a relative noise model would punish patterns with large
voltages). Reported quantities:
    data      number of used measurements
    DOF       number of singular values of J / sigma_n above 1: parameter combinations whose effect
              on the data is larger than the noise ("independent pieces of information")
    S_center  mean column norm of J / sigma_n (sensitivity) for parameters with r < R/3
    S_wall    same for r > 2R/3; S_center / S_wall shows how strongly the pattern looks into the
              middle of the pipe (EIT is always most sensitive at the wall)
    S_gap     sensitivity of the layers between the rings (|z| in [15, 47] mm) relative to the layers
              in the ring planes: how well the volume between the electrode planes is seen
Figure: singular value spectra, sensitivity vs. height z, sensitivity vs. radius.

    python analyze_patterns.py
    python analyze_patterns.py --patterns 64N 64N+axial 64N3D 64N+trig4 --snr 60 --mesh inverse
"""
import argparse
import time
from pathlib import Path

import numpy as np

from backward.param_grid import ParamGrid
from backward.solvers import InverseModel
from core.config import MESH_PRESETS, GridSpec, SensorConfig
from core.electrodes import Electrodes
from core.mesh import Mesh
from core.patterns import Protocol

HERE = Path(__file__).resolve().parent
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # fixed categorical order


def analyse(model, sigma_n, R):
    V0, J = model.reference()
    Js = J / sigma_n
    s = np.linalg.svd(Js, compute_uv=False)
    g = model.grid
    col = np.linalg.norm(Js, axis=0) / np.sqrt(g.volume / g.volume.mean())      # per unit volume
    r = np.hypot(g.centroid[:, 0], g.centroid[:, 1])
    z = np.abs(g.centroid[:, 2])
    zr = np.array([abs(q.z) for q in model.mesh.el.rings])
    in_plane = np.min(np.abs(z[:, None] - zr[None]), axis=1) < 0.008
    gap = (z > 0.015) & (z < zr.max() - 0.015)
    return dict(V0=V0, s=s, col=col, dof=int((s > 1).sum()),
                S_center=col[r < R / 3].mean(), S_wall=col[r > 2 * R / 3].mean(),
                S_gap=col[gap].mean() / col[in_plane].mean())


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--patterns", nargs="+",
                    default=["64N", "64NC", "64N+axial", "64N+through", "64N3D", "64N+trig4"])
    ap.add_argument("--measurement", default="single", choices=["single", "adjacent"])
    ap.add_argument("--diameter", type=float, default=124.0, help="[mm]")
    ap.add_argument("--snr", type=float, default=60.0, help="SNR [dB] of the reference pattern")
    ap.add_argument("--reference", default="64N", help="pattern that defines the absolute noise level")
    ap.add_argument("--mesh", default="inverse", choices=list(MESH_PRESETS))
    ap.add_argument("--out", default=str(HERE / "results" / "patterns"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cfg = SensorConfig(diameter=a.diameter * 1e-3)
    cfg.validate()
    el = Electrodes.from_config(cfg)
    mesh = Mesh(el, cfg.length, MESH_PRESETS[a.mesh])
    grid = ParamGrid(cfg.radius, [r.z for r in el.rings], GridSpec())
    print(f"mesh: {mesh.summary()}\nparameters: {grid.n}")

    ref = InverseModel(mesh, grid, Protocol.build(el, a.reference, a.measurement, cfg.current),
                       cfg.sigma_water, cfg.z_contact)
    sigma_n = np.sqrt(np.mean(ref.reference()[0] ** 2)) * 10 ** (-a.snr / 20)
    print(f"absolute noise: {sigma_n*1e6:.2f} uV  (= {a.snr:.0f} dB w.r.t. rms V_ref of '{a.reference}')\n")

    res = {}
    hdr = f"{'pattern':<16s}{'channels':>9s}{'data':>7s}{'DOF':>6s}{'S_center':>10s}{'S_wall':>9s}{'ctr/wall':>9s}{'S_gap':>7s}{'max|V|':>9s}"
    print(hdr)
    for p in a.patterns:
        t = time.time()
        prot = Protocol.build(el, p, a.measurement, cfg.current)
        r = analyse(InverseModel(mesh, grid, prot, cfg.sigma_water, cfg.z_contact), sigma_n, cfg.radius)
        r.update(n_exc=prot.n_exc, n_data=prot.n_data, sec=time.time() - t)
        res[p] = r
        print(f"{p:<16s}{prot.n_exc:9d}{prot.n_data:7d}{r['dof']:6d}{r['S_center']:10.3g}{r['S_wall']:9.3g}"
              f"{r['S_center']/r['S_wall']:9.3f}{r['S_gap']:7.2f}{np.abs(r['V0']).max()*1e3:7.0f}mV")

    with open(out / "patterns.md", "w") as f:
        f.write(f"Pattern comparison: D = {a.diameter:.0f} mm, {a.measurement} measurement, {a.mesh} mesh, "
                f"{grid.n} parameters, noise {sigma_n*1e6:.2f} uV ({a.snr:.0f} dB w.r.t. {a.reference})\n\n")
        f.write("| pattern | channels | data | DOF | S_center | S_wall | center/wall | S_gap | max abs V [mV] |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for p, r in res.items():
            f.write(f"| `{p}` | {r['n_exc']} | {r['n_data']} | {r['dof']} | {r['S_center']:.3g} | {r['S_wall']:.3g} | "
                    f"{r['S_center']/r['S_wall']:.3f} | {r['S_gap']:.2f} | {np.abs(r['V0']).max()*1e3:.0f} |\n")
    np.savez(out / "patterns.npz", **{f"{p}__{k}": v for p, r in res.items() for k, v in r.items()
                                      if isinstance(v, np.ndarray)}, sigma_n=sigma_n)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    zc = 0.5 * (grid.z_edges[1:] + grid.z_edges[:-1]) * 1e3
    r_all = np.hypot(grid.centroid[:, 0], grid.centroid[:, 1])
    rb = np.linspace(0, cfg.radius, 7)
    rc = 0.5 * (rb[1:] + rb[:-1]) * 1e3
    for (p, r), c in zip(res.items(), COLORS * 3):
        lab = f"{p}  (DOF {r['dof']})"
        s_ref = res[a.patterns[0]]["s"]
        n = int((s_ref > 1e-3).sum())
        axs[0].semilogy(np.arange(1, n + 1), r["s"][:n] / s_ref[:n], color=c, lw=2, label=lab)
        prof = r["col"].reshape(grid.nl, grid.nt).mean(axis=1)
        axs[1].semilogx(prof, zc, color=c, lw=2, label=p)
        rad = [r["col"][(r_all >= lo) & (r_all < hi)].mean() for lo, hi in zip(rb[:-1], rb[1:])]
        axs[2].semilogy(rc, rad, color=c, lw=2, marker="o", ms=8, label=p)
    axs[0].set(xlabel="index i of singular value", ylabel=f"s_i / s_i({a.patterns[0]})",
               title=f"Singular values relative to {a.patterns[0]} (DOF = #s_i > noise)")
    for q in el.rings:
        axs[1].axhline(q.z * 1e3, color="0.6", lw=0.8, ls=":")
    axs[1].set(xlabel="sensitivity (column norm of J / σ_noise)", ylabel="z [mm]",
               title="Sensitivity vs. height (dotted: electrode rings)")
    axs[2].set(xlabel="radius r [mm]  (wall = %.0f mm)" % (cfg.radius * 1e3),
               ylabel="sensitivity (column norm of J / σ_noise)", title="Sensitivity vs. radius")
    for ax in axs:
        ax.grid(alpha=0.2, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Excitation patterns, D = {a.diameter:.0f} mm, {a.measurement} measurement, "
                 f"noise {sigma_n*1e6:.1f} µV", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "patterns.png", dpi=130)
    print(f"\n-> {out/'patterns.md'}, {out/'patterns.png'}")


if __name__ == "__main__":
    main()
