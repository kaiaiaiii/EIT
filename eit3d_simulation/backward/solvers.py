"""
solvers.py - reconstruction algorithms on an FEM model.

InverseModel bundles the inverse mesh, CEM solver, parameter grid and protocol.

one_step   linearised difference imaging (one Gauss-Newton step from the homogeneous water state)
               ds = (J^T J + lambda R)^-1 J^T dv
gauss_newton   regularised iterative Gauss-Newton on difference data
               target  V* = F(sigma_bg) + (v_obj - v_ref)    (model error of the reference cancels)
               min  ||V* - F(s)||^2 + lambda (s - s_bg)^T R (s - s_bg),   s in [s_min, s_max]
           Each iteration re-solves the FEM and rebuilds J; step length by backtracking; the
           box constraint (e.g. s <= sigma_water: bubbles can only lower sigma) by projection.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve as dense_solve

from core.fem import CEMSolver
from core.mesh import Mesh
from core.patterns import Protocol
from .jacobian import forward_and_jacobian
from .param_grid import ParamGrid
from .regularization import prior


class InverseModel:
    def __init__(self, mesh: Mesh, grid: ParamGrid, protocol: Protocol, sigma_bg, z_contact):
        self.mesh, self.grid, self.protocol, self.sigma_bg = mesh, grid, protocol, sigma_bg
        self.solver = CEMSolver(mesh, z_contact)
        self.P = grid.projection(mesh)
        self._ref = None

    def element_sigma(self, s):
        return self.sigma_bg + self.P @ (s - self.sigma_bg)

    def forward(self, s, jac=True):
        return forward_and_jacobian(self.solver, self.element_sigma(s), self.protocol, self.P, jac)

    def reference(self):
        """Model data and Jacobian at the homogeneous background (cached)."""
        if self._ref is None:
            self._ref = self.forward(np.full(self.grid.n, self.sigma_bg))
        return self._ref


@dataclass
class Result:
    sigma: np.ndarray                        # reconstructed conductivity per parameter
    dsigma: np.ndarray                       # sigma - sigma_bg
    history: list = field(default_factory=list)   # (iteration, data misfit, objective)


def _weights(dv, noise_std):
    return None if not noise_std else np.full(dv.shape, 1.0 / noise_std)


def one_step(model: InverseModel, dv, prior_kind="noser", lam=0.05, clip=None):
    _, J = model.reference()
    JtJ = J.T @ J
    R = prior(prior_kind, JtJ, model.grid)
    ds = dense_solve(JtJ + lam * R, J.T @ dv, assume_a="pos")
    if clip == "negative":                   # bubbles only: positive artefacts are removed
        ds = np.minimum(ds, 0.0)
    res = np.linalg.norm(J @ ds - dv) / np.linalg.norm(dv)
    return Result(model.sigma_bg + ds, ds, [(1, res, np.nan)])


def gauss_newton(model: InverseModel, dv, prior_kind="noser", lam=0.05, n_iter=5,
                 bounds=(None, None), verbose=True):
    V0, J0 = model.reference()
    target = V0 + dv
    R = prior(prior_kind, J0.T @ J0, model.grid)
    s_bg = np.full(model.grid.n, model.sigma_bg)
    lo = -np.inf if bounds[0] is None else bounds[0]
    hi = np.inf if bounds[1] is None else bounds[1]

    def objective(V, s):
        r = target - V
        d = s - s_bg
        return r @ r + lam * d @ R @ d, np.linalg.norm(r) / np.linalg.norm(dv)

    s, V, J = s_bg.copy(), V0, J0
    f, mis = objective(V, s)
    hist = [(0, mis, f)]
    for it in range(1, n_iter + 1):
        g = J.T @ (target - V) - lam * R @ (s - s_bg)
        step = dense_solve(J.T @ J + lam * R, g, assume_a="pos")
        alpha, accepted = 1.0, False
        while alpha > 1e-3:
            s_new = np.clip(s + alpha * step, lo, hi)
            V_new, _ = model.forward(s_new, jac=False)
            f_new, mis_new = objective(V_new, s_new)
            if f_new < f:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            if verbose:
                print(f"   GN it {it}: no further decrease, stop")
            break
        s, f, mis = s_new, f_new, mis_new
        hist.append((it, mis, f))
        if verbose:
            print(f"   GN it {it}: step {alpha:.3g}, rel. misfit {mis:.4f}, objective {f:.4e}")
        if it < n_iter:
            V, J = model.forward(s)
    return Result(s, s - model.sigma_bg, hist)
