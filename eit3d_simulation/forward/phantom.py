"""
phantom.py - water-filled pipe with spherical gas bubbles.

The conductivity of each tetrahedron is mixed linearly from its gas volume fraction f:
    sigma_e = (1 - f) sigma_water + f sigma_gas
f is estimated with a fixed set of interior sample points per element, so bubbles smaller than
an element still change the conductivity smoothly (no "all or nothing" voxelisation).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Bubble:
    center: np.ndarray    # (3,) [m]
    radius: float         # [m]

    def __str__(self):
        c = self.center * 1e3
        return f"bubble at ({c[0]:+6.1f}, {c[1]:+6.1f}, {c[2]:+6.1f}) mm, d = {2e3*self.radius:4.1f} mm"


def parse_bubbles(text):
    """'x,y,z,r; x,y,z,r' in mm -> list[Bubble]."""
    out = []
    for item in text.split(";"):
        if item.strip():
            x, y, z, r = (float(v) * 1e-3 for v in item.split(","))
            out.append(Bubble(np.array([x, y, z]), r))
    return out


def random_bubbles(radius_pipe, n, r_min, r_max, z_range, rng, wall_gap=0.002, max_tries=10000):
    """n non-overlapping bubbles uniformly distributed in the pipe cross-section and z_range."""
    out = []
    for _ in range(max_tries):
        if len(out) == n:
            break
        r = rng.uniform(r_min, r_max)
        rho = (radius_pipe - r - wall_gap) * np.sqrt(rng.uniform())
        phi = rng.uniform(0, 2 * np.pi)
        c = np.array([rho * np.cos(phi), rho * np.sin(phi), rng.uniform(*z_range)])
        if all(np.linalg.norm(c - b.center) > r + b.radius + wall_gap for b in out):
            out.append(Bubble(c, r))
    if len(out) < n:
        raise RuntimeError("could not place all bubbles - reduce number or size")
    return out


def _sample_points(n=27, seed=1):
    """Fixed barycentric sample points (uniform in a tetrahedron)."""
    w = np.random.default_rng(seed).dirichlet(np.ones(4), size=n)
    return w


def gas_fraction(mesh, bubbles, n_samples=27):
    """Gas volume fraction per element, shape (E,)."""
    frac = np.zeros(mesh.n_elem)
    if not bubbles:
        return frac
    W = _sample_points(n_samples)
    h = np.cbrt(6 * mesh.vol) * 1.5                       # generous element size
    X = mesh.nodes[mesh.tets]                             # (E, 4, 3)
    for b in bubbles:
        cand = np.flatnonzero(np.linalg.norm(mesh.centroid - b.center, axis=1) < b.radius + h)
        pts = np.einsum("sk,ekj->esj", W, X[cand])        # (n_cand, n_samples, 3)
        inside = np.linalg.norm(pts - b.center, axis=2) < b.radius
        frac[cand] = np.maximum(frac[cand], inside.mean(axis=1))   # bubbles do not overlap
    return frac


def conductivity(mesh, bubbles, sigma_water, sigma_gas):
    """Element conductivity and gas fraction."""
    f = gas_fraction(mesh, bubbles)
    return (1 - f) * sigma_water + f * sigma_gas, f
