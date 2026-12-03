"""
symmetry.py - sensor symmetries for data augmentation (any excitation / measurement protocol).

A geometric transform T of the sensor (rotation by a multiple of 2 pi / gcd(ring sizes), mirror
y -> -y, flip z -> -z which swaps the top and bottom ring) permutes the electrodes: l -> perm[l].
If the transformed phantom is measured, the physics is identical up to that relabelling:
    U'_{k'}[perm[l]] = s_k U_k[l]          when  I[:, k'] = s_k * (I[:, k] permuted),  s_k = +-1
    V'[k', m']      = s_k t_m V[k, m]      when  M[:, m'] = t_m * (M[:, m] permuted),  t_m = +-1
So one simulated sample yields up to |G| exact training samples (16 rotations x 2 x 2 = 64 for the
default 32/16/16 sensor) - but only if the protocol maps onto itself under T. This is checked
channel by channel; transforms that do not map the protocol onto itself are rejected (e.g.
'skew45' is not mirror symmetric, 'trig' sin/cos channels are not permuted by most rotations).
The mask is mapped consistently (touched electrodes are permuted as well).
"""
import numpy as np


def _match(A, B, tol=1e-6):
    """For every column of B find (index j, sign s) with A[:, j] = s * B[:, col]; None if impossible."""
    scale = np.abs(A).max()
    key = lambda v: tuple(np.round(v / scale / tol).astype(np.int64))  # noqa: E731
    lut = {}
    for j in range(A.shape[1]):
        lut.setdefault(key(A[:, j]), (j, 1.0))
        lut.setdefault(key(-A[:, j]), (j, -1.0))
    out_j, out_s = np.empty(B.shape[1], dtype=int), np.empty(B.shape[1])
    for c in range(B.shape[1]):
        hit = lut.get(key(B[:, c]))
        if hit is None:
            return None
        out_j[c], out_s[c] = hit
    if len(set(out_j.tolist())) != B.shape[1]:
        return None
    return out_j, out_s


class Symmetry:
    def __init__(self, el, prot, rot=0, mirror=False, flip=False):
        n_sym = int(np.gcd.reduce([r.n_electrodes for r in el.rings]))
        self.rot, self.mirror, self.flip = rot, mirror, flip
        self.alpha = 2 * np.pi * rot / n_sym
        ang = el.angle * (-1 if mirror else 1) + self.alpha
        z = -el.z if flip else el.z
        perm = np.empty(el.n, dtype=int)
        for l in range(el.n):
            d = np.abs(np.angle(np.exp(1j * (el.angle - ang[l])))) + 10 * np.abs(el.z - z[l])
            perm[l] = int(np.argmin(d))
        if len(set(perm.tolist())) != el.n or np.max(np.abs(np.angle(np.exp(1j * (el.angle[perm] - ang))))) > 1e-6:
            raise ValueError("electrode layout not symmetric under this transform")
        self.perm = perm
        Ip = np.zeros_like(prot.I); Ip[perm] = prot.I
        Mp = np.zeros_like(prot.M); Mp[perm] = prot.M
        mk, mm = _match(prot.I, Ip), _match(prot.M, Mp)
        if mk is None or mm is None:
            raise ValueError("protocol not invariant under this transform")
        (self.k_map, self.k_sign), (self.m_map, self.m_sign) = mk, mm
        mask_t = np.zeros_like(prot.mask)
        mask_t[np.ix_(self.k_map, self.m_map)] = prot.mask
        if not np.array_equal(mask_t, prot.mask):
            raise ValueError("measurement mask not invariant under this transform")

    def __repr__(self):
        return f"Symmetry(rot={self.rot}, mirror={self.mirror}, flip={self.flip})"

    def voltages(self, V):
        """Full data matrix V (..., nE, nM) of a phantom -> data of the transformed phantom."""
        out = np.empty_like(V)
        idx = (Ellipsis,) + np.ix_(self.k_map, self.m_map)
        out[idx] = V * (self.k_sign[:, None] * self.m_sign[None, :])
        return out

    def points(self, p):
        p = np.array(p, dtype=float)
        if self.mirror:
            p[..., 1] *= -1
        c, s = np.cos(self.alpha), np.sin(self.alpha)
        x, y = p[..., 0].copy(), p[..., 1].copy()
        p[..., 0], p[..., 1] = c * x - s * y, s * x + c * y
        if self.flip:
            p[..., 2] *= -1
        return p

    def bubbles(self, arr):
        """(n, 4) bubble array (x, y, z, r); nan rows stay nan."""
        out = arr.copy()
        out[:, :3] = self.points(arr[:, :3])
        return out


def all_symmetries(el, prot):
    """All transforms (rotations x mirror x flip) under which the protocol is invariant."""
    n_sym = int(np.gcd.reduce([r.n_electrodes for r in el.rings]))
    out = []
    for rot in range(n_sym):
        for mirror in (False, True):
            for flip in (False, True):
                try:
                    out.append(Symmetry(el, prot, rot, mirror, flip))
                except ValueError:
                    pass
    return out
