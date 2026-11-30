"""
jacobian.py - sensitivity matrix by the adjoint (reciprocity) method.

For measurement functional m (V_m = M_m^T U) and excitation d (current I_d), with u_d the field of
I_d and v_m the field produced when M_m itself is injected as a current pattern:
    dV_(d,m) / dsigma_e = - int_e grad u_d . grad v_m dV                (Geselowitz / adjoint)
For P1 elements both gradients are constant per element -> - vol_e (grad u_d . grad v_m).
Only nE + nM forward solves are needed for the full Jacobian.
"""
import numpy as np

from core.fem import CEMSolver
from core.patterns import Protocol


def field_gradients(mesh, u):
    """Gradients per element for every column of u: (E, k, 3)."""
    return np.einsum("eaj,eak->ekj", mesh.grad, u[mesh.tets])


def forward_and_jacobian(solver: CEMSolver, sigma, protocol: Protocol, P, need_jacobian=True):
    """Model data V(sigma) (masked vector) and Jacobian w.r.t. the parameters (n_data x n_param)."""
    fac = solver.factorize(sigma)
    u, U = fac.solve(protocol.I)
    V = protocol.extract(U)
    if not need_jacobian:
        return V, None
    v, _ = fac.solve(protocol.M)
    mesh = solver.mesh
    gu, gv = field_gradients(mesh, u), field_gradients(mesh, v)
    PT = P.T.tocsr()
    rows = []
    for d in range(len(protocol.exc)):
        m = protocol.mask[d]
        dot = np.einsum("ej,emj->em", gu[:, d], gv[:, m]) * mesh.vol[:, None]   # (E, n_m)
        rows.append(-(PT @ dot).T)
    return V, np.vstack(rows)
