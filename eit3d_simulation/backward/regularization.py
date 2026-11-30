"""
regularization.py - prior / penalty matrices R for  min ||J ds - dv||^2 + lambda ds^T R ds.

All priors are scaled to trace(R) = trace(J^T J), so lambda is dimensionless and comparable.
    noser     diag(J^T J)                    (Cheney et al. 1990) - compensates weak central sensitivity
    tikhonov  identity
    laplace   graph Laplacian L^T L of the parameter neighbourhood (smoothness), + small identity
"""
import numpy as np
import scipy.sparse as sp


def prior(kind, JtJ, grid=None):
    kind = kind.lower()
    n = JtJ.shape[0]
    if kind == "noser":
        R = np.diag(np.diag(JtJ))
    elif kind == "tikhonov":
        R = np.eye(n)
    elif kind == "laplace":
        pairs, dist = grid.adjacency()
        w = 1.0 / dist
        k = len(pairs)
        D = sp.coo_matrix((np.r_[w, -w], (np.r_[np.arange(k), np.arange(k)], np.r_[pairs[:, 0], pairs[:, 1]])),
                          shape=(k, n)).tocsr()
        L = (D.T @ D).toarray()
        R = L + 1e-3 * np.trace(L) / n * np.eye(n)
    else:
        raise ValueError(f"unknown prior '{kind}'")
    return R * (np.trace(JtJ) / np.trace(R))
