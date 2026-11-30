#!/usr/bin/env python3
"""
run_eit3d.py - 3D EIT of a water-filled pipe with gas bubbles: FEM forward simulation + reconstruction.

Sensor (defaults, see core/config.py): 32-electrode ring at half height (z = 0) that can excite,
16-electrode rings of the same electrodes 62 mm above and below. Complete Electrode Model, P1 tetrahedra.

Pipeline
    1. build sensor geometry and excitation/measurement protocol           core/
    2. forward: fine mesh, water + bubbles -> noisy reference/object data  forward/
    3. backward: coarser FEM mesh (different from 2, no inverse crime),
       Jacobian by adjoint method, one-step or iterative Gauss-Newton     backward/
    4. gas fraction (Maxwell), metrics, figure, optional VTK              backward/postprocess.py, viz/

Examples
    python run_eit3d.py --diameter 124 --pattern 64N
    python run_eit3d.py --diameter 100 --pattern 64NC --method gn --iter 4
    python run_eit3d.py --pattern "adjacent+axial" --measurement adjacent
    python run_eit3d.py --pattern my_pattern.csv --bubbles "20,0,0,10; -25,10,62,8"
    python run_eit3d.py --data measured.npz        # reconstruct externally supplied v_ref/v_obj
"""
import argparse
import time
from pathlib import Path

import numpy as np

from core.config import MESH_PRESETS, GridSpec, SensorConfig
from core.electrodes import Electrodes
from core.mesh import Mesh
from core.patterns import Protocol
from forward.phantom import parse_bubbles, random_bubbles
from forward.simulate import Measurement, simulate
from backward.param_grid import ParamGrid
from backward.postprocess import maxwell_gas_fraction, metrics
from backward.solvers import InverseModel, gauss_newton, one_step

HERE = Path(__file__).resolve().parent


def parse_args():
    ap = argparse.ArgumentParser(description="3D EIT reconstruction (FEM, CEM) of a pipe with gas bubbles",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = ap.add_argument_group("sensor")
    g.add_argument("--diameter", type=float, default=124.0, help="inner pipe diameter [mm]")
    g.add_argument("--pattern", default="64N",
                   help="excitation pattern: 64N, 64NC, adjacent, opposite, dist<k>, 'mid=dist2,top=dist1', "
                        "axial, combinations with '+', or a CSV file with pairs A,B")
    g.add_argument("--measurement", default="single", choices=["single", "adjacent"])
    g.add_argument("--drive-rings", default="mid,top,bottom", help="rings allowed to inject current")
    g.add_argument("--length", type=float, default=310.0, help="simulated pipe section [mm]")
    g.add_argument("--ring-spacing", type=float, default=62.0, help="middle ring <-> outer rings [mm]")
    g.add_argument("--el-width", type=float, default=6.0, help="electrode width [mm]")
    g.add_argument("--el-height", type=float, default=10.0, help="electrode height [mm]")
    g.add_argument("--current", type=float, default=1.0, help="excitation current [mA]")
    g.add_argument("--sigma-water", type=float, default=0.05, help="water conductivity [S/m]")

    g = ap.add_argument_group("phantom / data")
    g.add_argument("--n-bubbles", type=int, default=5)
    g.add_argument("--bubble-d", type=float, nargs=2, default=(12.0, 26.0), metavar=("DMIN", "DMAX"),
                   help="range of random bubble diameters [mm]")
    g.add_argument("--bubbles", help="explicit bubbles 'x,y,z,r; ...' in mm (z = 0: middle ring)")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--snr", type=float, default=60.0, help="SNR [dB] w.r.t. rms reference voltage (inf = none)")
    g.add_argument("--data", help="npz with v_ref, v_obj to reconstruct instead of simulating")
    g.add_argument("--fwd-mesh", default="forward", choices=list(MESH_PRESETS))

    g = ap.add_argument_group("reconstruction")
    g.add_argument("--method", default="onestep", choices=["onestep", "gn"])
    g.add_argument("--prior", default="laplace", choices=["noser", "tikhonov", "laplace"])
    g.add_argument("--lam", type=float, default=0.03, help="regularisation parameter")
    g.add_argument("--iter", type=int, default=4, help="Gauss-Newton iterations")
    g.add_argument("--no-bound", action="store_true", help="GN: do not enforce sigma <= sigma_water")
    g.add_argument("--inv-mesh", default="inverse", choices=list(MESH_PRESETS))
    g.add_argument("--voxel-dz", type=float, default=12.5, help="layer thickness of the parameter grid [mm]")
    g.add_argument("--check-jacobian", action="store_true", help="compare J with a finite difference")

    g = ap.add_argument_group("output")
    g.add_argument("--out", default=str(HERE / "results"))
    g.add_argument("--show", action="store_true", help="open the figure window")
    g.add_argument("--vtk", action="store_true", help="write .vtu files for ParaView (needs pyvista)")
    return ap.parse_args()


def main():
    a = parse_args()
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = SensorConfig(diameter=a.diameter * 1e-3, length=a.length * 1e-3, ring_spacing=a.ring_spacing * 1e-3,
                       el_width=a.el_width * 1e-3, el_height=a.el_height * 1e-3, current=a.current * 1e-3,
                       sigma_water=a.sigma_water, drive_rings=tuple(s.strip() for s in a.drive_rings.split(",")))
    cfg.validate()
    el = Electrodes.from_config(cfg)
    prot = Protocol.build(el, a.pattern, a.measurement, cfg.current)
    print(f"Sensor: D = {a.diameter:.0f} mm, {el.n} electrodes "
          + ", ".join(f"{r.name}: {r.n_electrodes} @ z={r.z*1e3:+.0f} mm" for r in el.rings))
    print(f"Protocol: pattern '{a.pattern}' -> {len(prot.exc)} channels, measurement '{a.measurement}', "
          f"{prot.n_data} data values")

    # ---------------- forward problem / data ----------------
    rng = np.random.default_rng(a.seed)
    zr = [r.z for r in el.rings]
    if a.bubbles:
        bubbles = parse_bubbles(a.bubbles)
    elif a.data:
        bubbles = []
    else:
        bubbles = random_bubbles(cfg.radius, a.n_bubbles, a.bubble_d[0] / 2e3, a.bubble_d[1] / 2e3,
                                 (min(zr) - 0.01, max(zr) + 0.01), rng)
    for b in bubbles:
        print("  ", b)

    if a.data:
        d = np.load(a.data)
        assert d["v_ref"].shape == (prot.n_data,), "data do not match the chosen pattern/measurement"
        meas = Measurement(d["v_ref"], d["v_obj"], d["v_ref"], d["v_obj"], float(d.get("noise_std", 0.0)),
                           None, None)
        fwd_mesh = None
    else:
        t = time.time()
        fwd_mesh = Mesh(el, cfg.length, MESH_PRESETS[a.fwd_mesh])
        print(f"Forward mesh: {fwd_mesh.summary()}")
        meas = simulate(fwd_mesh, prot, bubbles, cfg.sigma_water, cfg.sigma_gas, cfg.z_contact, a.snr, rng)
        meas.save(out / "data.npz", prot)
        print(f"Simulated data in {time.time()-t:.1f} s: max|V_ref| = {np.abs(meas.v_ref_clean).max()*1e3:.1f} mV, "
              f"max|dV| = {np.abs(meas.v_obj_clean-meas.v_ref_clean).max()*1e3:.2f} mV, "
              f"noise std = {meas.noise_std*1e6:.2f} uV")

    # ---------------- inverse problem ----------------
    t = time.time()
    inv_mesh = Mesh(el, cfg.length, MESH_PRESETS[a.inv_mesh])
    grid = ParamGrid(cfg.radius, zr, GridSpec(dz=a.voxel_dz * 1e-3))
    model = InverseModel(inv_mesh, grid, prot, cfg.sigma_water, cfg.z_contact)
    print(f"Inverse mesh: {inv_mesh.summary()}")
    print(f"Parameters: {grid.n} ({grid.nt} triangles x {grid.nl} layers, "
          f"z = {grid.z_edges[0]*1e3:+.0f} ... {grid.z_edges[-1]*1e3:+.0f} mm)")
    V0, J = model.reference()
    print(f"Jacobian {J.shape} in {time.time()-t:.1f} s; model vs. data reference mismatch "
          f"{np.linalg.norm(V0-meas.v_ref)/np.linalg.norm(meas.v_ref)*100:.2f} %")

    if a.check_jacobian:
        p = int(np.argmax(np.abs(J).sum(axis=0)))
        h = 1e-4 * cfg.sigma_water
        s = np.full(grid.n, cfg.sigma_water); s[p] += h
        Vh, _ = model.forward(s, jac=False)
        fd = (Vh - V0) / h
        print(f"Jacobian check (parameter {p}): rel. error vs finite difference "
              f"{np.linalg.norm(fd-J[:, p])/np.linalg.norm(fd):.2e}")

    t = time.time()
    if a.method == "onestep":
        res = one_step(model, meas.dv, a.prior, a.lam)
    else:
        res = gauss_newton(model, meas.dv, a.prior, a.lam, a.iter,
                           bounds=(1e-3 * cfg.sigma_water, None if a.no_bound else cfg.sigma_water))
    print(f"Reconstruction ({a.method}, prior {a.prior}, lambda {a.lam}) in {time.time()-t:.1f} s, "
          f"rel. data residual {res.history[-1][1]:.3f}")

    # ---------------- evaluation & output ----------------
    est_gas = maxwell_gas_fraction(np.maximum(res.sigma, 1e-12), cfg.sigma_water)
    if fwd_mesh is not None:
        true_gas = grid.average(fwd_mesh, meas.gas_frac)
        mt = metrics(grid, true_gas, est_gas, bubbles)
        print(f"Correlation true/reconstructed gas fraction: {mt['corr']:.2f}")
        print(f"Gas volume in ROI: true {mt['gas_volume_true']*1e6:.1f} cm^3, "
              f"reconstructed {mt['gas_volume_est']*1e6:.1f} cm^3 "
              f"(void fraction {mt['void_fraction_true']*100:.2f} % / {mt['void_fraction_est']*100:.2f} %)")
        for b, pos, err in mt["localisation"]:
            if pos is None:
                print(f"   {b}: no reconstructed gas above 30 % of the image maximum nearby")
            else:
                print(f"   {b}: found at ({pos[0]*1e3:+.1f}, {pos[1]*1e3:+.1f}, {pos[2]*1e3:+.1f}) mm, "
                      f"error {err*1e3:.1f} mm")
    else:
        true_gas = np.zeros(grid.n)

    np.savez(out / "reconstruction.npz", sigma=res.sigma, dsigma=res.dsigma, gas=est_gas, true_gas=true_gas,
             centroid=grid.centroid, volume=grid.volume, z_edges=grid.z_edges, exc=prot.exc)
    from viz.plots import export_vtk, plot_results
    title = (f"3D EIT, pipe Ø {a.diameter:.0f} mm, pattern {a.pattern} ({len(prot.exc)} ch.), "
             f"{a.method} / {a.prior} λ={a.lam}, SNR {a.snr:.0f} dB")
    plot_results(cfg, el, grid, bubbles, res, true_gas, est_gas, meas, title, out / "result.png", a.show)
    print(f"Figure: {out / 'result.png'}")
    if a.vtk:
        export_vtk(str(out / "reconstruction.vtu"), inv_mesh,
                   {"sigma": model.element_sigma(res.sigma),
                    "gas_fraction": maxwell_gas_fraction(model.element_sigma(res.sigma), cfg.sigma_water)})
        if fwd_mesh is not None:
            export_vtk(str(out / "phantom.vtu"), fwd_mesh, {"sigma": meas.sigma, "gas_fraction": meas.gas_frac})
        print(f"VTK files in {out}")
    print(f"Total {time.time()-t0:.1f} s")


if __name__ == "__main__":
    main()
