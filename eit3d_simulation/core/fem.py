"""
fem.py - Complete Electrode Model (CEM), P1 finite elements.

Quasi-static, purely resistive:   div(sigma grad u) = 0   in the pipe
CEM boundary conditions on electrode e_l (Somersalo, Cheney, Isaacson 1992):
    u + z_l sigma du/dn = U_l,     int_{e_l} sigma du/dn dS = I_l,    sigma du/dn = 0 elsewhere
Weak form ->  [ K(sigma) + B   C ] [u]   [0]
              [ C^T           D ] [U] = [I]
    K_ij  = int sigma grad phi_i . grad phi_j dV
    B_ij  = sum_l 1/z_l int_{e_l} phi_i phi_j dS
    C_il  = -1/z_l int_{e_l} phi_i dS,      D_ll = |e_l| / z_l
The potential is fixed by grounding node 0; electrode voltages are returned with zero mean.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .mesh import Mesh


class CEMSolver:
    def __init__(self, mesh: Mesh, z_contact):
        self.mesh = mesh
        N, L = mesh.n_nodes, mesh.el.n
        self.N, self.L = N, L
        rows, cols, vals = [], [], []
        mass = (np.ones((3, 3)) + np.eye(3)) / 12.0            # int_T phi_i phi_j = |T|/12 (1 + delta_ij)
        for l, (f, a) in enumerate(mesh.el_faces):
            rows.append(np.repeat(f, 3, axis=1).ravel()); cols.append(np.tile(f, (1, 3)).ravel())
            vals.append((a[:, None, None] * mass / z_contact).ravel())
            ci = np.repeat(-a / 3.0 / z_contact, 3)
            rows += [f.ravel(), np.full(f.size, N + l)]
            cols += [np.full(f.size, N + l), f.ravel()]
            vals += [ci, ci]
            rows.append([N + l]); cols.append([N + l]); vals.append([a.sum() / z_contact])
        self.A_bnd = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                   shape=(N + L, N + L)).tocsc()
        t = mesh.tets
        self._r = np.repeat(t, 4, axis=1).ravel()
        self._c = np.tile(t, (1, 4)).ravel()
        self._keep = np.arange(1, N + L)

    def system(self, sigma):
        K = sp.coo_matrix(((sigma[:, None, None] * self.mesh.S).ravel(), (self._r, self._c)),
                          shape=self.A_bnd.shape)
        return (K.tocsc() + self.A_bnd).tocsc()

    def factorize(self, sigma):
        A = self.system(sigma)[self._keep][:, self._keep]
        # A is symmetric positive definite: symmetric ordering + diagonal pivots -> ~20x less work than default
        lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        return Factorization(lu, self)


class Factorization:
    def __init__(self, lu, solver):
        self.lu, self.s = lu, solver

    def solve(self, currents):
        """currents: (L, k) electrode currents (columns sum to 0). Returns u (N, k), U (L, k)."""
        N = self.s.N
        rhs = np.zeros((N + self.s.L, currents.shape[1]))
        rhs[N:] = currents
        x = np.zeros_like(rhs)
        x[self.s._keep] = self.lu.solve(rhs[self.s._keep])
        u, U = x[:N], x[N:]
        shift = U.mean(axis=0)
        return u - shift, U - shift
