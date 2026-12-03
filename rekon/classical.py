"""
classical.py - classical reconstruction on the voxel grid of the learned methods.

Uses the FEM inverse model of ../eit3d_simulation (inverse mesh, prism parameter grid, adjoint Jacobian):
    one-step   ds = (J^T J + lam R)^-1 J^T dv        (linear, precomputed matrix -> also the U-Net input)
    GN         iterative regularised Gauss-Newton with projection onto sigma <= sigma_water
Prior R = Tikhonov (identity, scaled to trace(J^T J), see backward/regularization.py).
Conductivity -> gas fraction by Maxwell's relation, then sampled on the voxel grid (nearest prism).

Data convention (same as make_dataset.py): dv_full = V(bubbles) - V(water), shape (nE, nM) [V],
the used entries are dv_full[mask] (row-major = Protocol.extract order = Jacobian row order).

    python classical.py --tune --data data/train          # choose lambda on training samples
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from common import MESH_PRESETS, VoxelGrid, add_noise, array_to_bubbles, build_sensor

from backward.param_grid import ParamGrid  # noqa: E402  (path set up by common)
from backward.postprocess import maxwell_gas_fraction  # noqa: E402
from backward.regularization import prior  # noqa: E402
from backward.solvers import InverseModel, gauss_newton  # noqa: E402
from core.config import GridSpec  # noqa: E402
from core.mesh import Mesh  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data" / "classical_cache.npz"


class Classical:
    def __init__(self, pattern="64N", measurement="single", diameter=124.0, nxy=32, nz=32, prior_kind="tikhonov",
                 mesh="inverse", need_model=True):
        self.cfg, self.el, self.prot = build_sensor(pattern, measurement, diameter)
        zr = [r.z for r in self.el.rings]
        self.grid = ParamGrid(self.cfg.radius, zr, GridSpec(dz=12.5e-3))
        self.vox = VoxelGrid.for_sensor(self.cfg, self.el, nxy, nz)
        self.inside = self.vox.inside()
        self.vidx = self.grid.locate(self.vox.centers().reshape(-1, 3)).reshape(self.vox.shape)
        self.prior_kind, self.sw = prior_kind, self.cfg.sigma_water
        self.mask = self.prot.mask
        key = f"{pattern}_{measurement}_{diameter}_{mesh}"
        if CACHE.exists() and str(np.load(CACHE)["key"]) == key and not need_model:
            c = np.load(CACHE)
            self.J, self.V0 = c["J"], c["V0"]
            self.model = None
        else:
            m = Mesh(self.el, self.cfg.length, MESH_PRESETS[mesh])
            self.model = InverseModel(m, self.grid, self.prot, self.sw, self.cfg.z_contact)
            self.V0, self.J = self.model.reference()
            CACHE.parent.mkdir(exist_ok=True)
            np.savez(CACHE, J=self.J, V0=self.V0, key=key)
        self.JtJ = self.J.T @ self.J
        self.R = prior(prior_kind, self.JtJ, self.grid)
        self._lin = {}

    # ---------------------------------------------------------------- linear
    def linear_matrix(self, lam):
        """(n_param x n_data) matrix of the one-step reconstruction, float32."""
        if lam not in self._lin:
            c = cho_factor(self.JtJ + lam * self.R)
            self._lin[lam] = cho_solve(c, self.J.T).astype(np.float32)
        return self._lin[lam]

    def vec(self, dv_full):
        return dv_full[..., self.mask]

    def one_step(self, dv_full, lam):
        """dv_full (..., nE, nM) -> relative change ds/sigma_water per parameter (..., n_param)."""
        return (self.vec(dv_full) @ self.linear_matrix(lam).T) / self.sw

    # ---------------------------------------------------------------- iterative
    def gauss_newton(self, dv_full, lam, n_iter=4):
        assert self.model is not None
        res = gauss_newton(self.model, self.vec(dv_full).astype(float), self.prior_kind, lam, n_iter,
                           bounds=(1e-3 * self.sw, self.sw), verbose=False)
        return res.dsigma / self.sw

    # ---------------------------------------------------------------- output
    def to_voxels(self, p):
        """Parameter field (..., n_param) -> voxel field (..., nz, ny, nx); outside ROI / pipe = 0."""
        v = np.take(p, np.maximum(self.vidx, 0), axis=-1)
        return np.where(self.vidx >= 0, v, 0.0) * (self.inside > 0)

    def gas(self, rel):
        """Relative change ds/sigma_w -> gas fraction (Maxwell), on voxels."""
        return self.to_voxels(maxwell_gas_fraction(self.sw * (1 + rel), self.sw))


def _score(pred, true, w):
    p, t = (pred * w).ravel(), (true * w).ravel()
    ww = np.broadcast_to(w, true.shape).ravel()
    mse = ((p - t) ** 2 * ww).sum() / ww.sum()
    pm, tm = p - (p * ww).sum() / ww.sum(), t - (t * ww).sum() / ww.sum()
    cc = (pm * tm * ww).sum() / np.sqrt((pm ** 2 * ww).sum() * (tm ** 2 * ww).sum() + 1e-30)
    return mse, cc


def main():
    """Choose lambda for one-step and GN on a small validation set simulated on the forward mesh
    (make_dataset.py --mesh forward --out data/val --seed 998), never on the test data."""
    from train import load_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "val"), help="forward-mesh validation set (not test!)")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--snr", type=float, default=60.0)
    ap.add_argument("--gn", action="store_true", help="also tune Gauss-Newton (slow)")
    ap.add_argument("--n-gn", type=int, default=12)
    ap.add_argument("--gn-lams", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3, 1e-2])
    a = ap.parse_args()
    meta, dv, bub = load_dir(a.data)
    dv, bub = dv[-a.n:], bub[-a.n:]
    C = Classical(str(meta["pattern"]), str(meta["measurement"]), float(meta["diameter"]), need_model=a.gn)
    rng = np.random.default_rng(7)
    dvn = add_noise(dv, float(meta["rms_ref"]), meta["mask"], a.snr, rng)
    truth = np.stack([C.vox.gas_fraction(array_to_bubbles(b)) * C.inside for b in bub])
    lams = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    print("one-step Tikhonov")
    for lam in lams:
        g = C.gas(C.one_step(dvn, lam))
        s = np.array([_score(g[i], truth[i], C.inside) for i in range(len(g))])
        print(f"  lam {lam:7.0e}  MSE {s[:, 0].mean():.3e}  CC {s[:, 1].mean():.3f}")
    if a.gn:
        print("Gauss-Newton Tikhonov (4 it.)")
        for lam in a.gn_lams:
            t = time.time()
            g = np.stack([C.gas(C.gauss_newton(dvn[i], lam)) for i in range(min(a.n_gn, len(dvn)))])
            s = np.array([_score(g[i], truth[i], C.inside) for i in range(len(g))])
            print(f"  lam {lam:7.0e}  MSE {s[:, 0].mean():.3e}  CC {s[:, 1].mean():.3f}  "
                  f"{(time.time()-t)/len(g):.1f} s/sample", flush=True)


if __name__ == "__main__":
    main()
