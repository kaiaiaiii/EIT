"""
param_grid.py - reconstruction parameters.

The unknown conductivity is represented on coarse prisms: (cross-section triangle) x (axial layer),
restricted to a region of interest (ROI) around the electrode rings. Each element of an FEM mesh
belongs to the prism containing its centroid; elements outside the ROI keep the background value.
    sigma_elem = sigma_bg + P (sigma_param - sigma_bg),   P: (E x n_param) 0/1 matrix
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import Delaunay

from core.config import GridSpec
from core.mesh import disk_mesh


class ParamGrid:
    def __init__(self, radius, z_rings, spec: GridSpec):
        self.R, self.spec = radius, spec
        xy, _ = disk_mesh(radius, spec.n_radial, 2 * np.pi * np.arange(spec.n_boundary) / spec.n_boundary)
        self.xy = xy
        self._dl = Delaunay(xy)
        self.tri = self._dl.simplices
        z0, z1 = min(z_rings) - spec.z_margin, max(z_rings) + spec.z_margin
        nl = max(1, int(round((z1 - z0) / spec.dz)))
        self.z_edges = np.linspace(z0, z1, nl + 1)
        self.nt, self.nl = len(self.tri), nl
        self.n = self.nt * self.nl
        p = xy[self.tri]
        self.tri_area = 0.5 * np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
        self.tri_centroid = p.mean(axis=1)
        zc = 0.5 * (self.z_edges[1:] + self.z_edges[:-1])
        self.centroid = np.column_stack([np.tile(self.tri_centroid, (nl, 1)), np.repeat(zc, self.nt)])
        self.volume = np.tile(self.tri_area, nl) * np.repeat(np.diff(self.z_edges), self.nt)

    def locate(self, pts):
        """Parameter index for points (n,3); -1 outside the ROI (z) . Points between the inscribed
        polygon and the circle are assigned to the nearest triangle."""
        pts = np.atleast_2d(pts)
        t = self._dl.find_simplex(pts[:, :2])
        out = t < 0
        if out.any():
            d = np.linalg.norm(pts[out, None, :2] - self.tri_centroid[None], axis=2)
            t[out] = d.argmin(axis=1)
        inside_pipe = np.hypot(pts[:, 0], pts[:, 1]) <= self.R * (1 + 1e-9)
        layer = np.searchsorted(self.z_edges, pts[:, 2], side="right") - 1
        ok = inside_pipe & (pts[:, 2] >= self.z_edges[0]) & (pts[:, 2] <= self.z_edges[-1])
        layer = np.clip(layer, 0, self.nl - 1)
        return np.where(ok, layer * self.nt + t, -1)

    def projection(self, mesh):
        """Sparse P (E x n): element -> parameter."""
        idx = self.locate(mesh.centroid)
        e = np.flatnonzero(idx >= 0)
        return sp.csr_matrix((np.ones(len(e)), (e, idx[e])), shape=(mesh.n_elem, self.n))

    def average(self, mesh, field, P=None):
        """Volume-weighted mean of an element field per parameter."""
        P = self.projection(mesh) if P is None else P
        w = P.T @ mesh.vol
        return (P.T @ (mesh.vol * field)) / np.maximum(w, 1e-30)

    def adjacency(self):
        """List of neighbouring parameter pairs (shared triangle edge in-layer, or same triangle in
        adjacent layers) with the distance between their centroids."""
        edges = {}
        for t, tri in enumerate(self.tri):
            for a, b in ((0, 1), (1, 2), (0, 2)):
                key = tuple(sorted((tri[a], tri[b])))
                edges.setdefault(key, []).append(t)
        pairs = [v for v in edges.values() if len(v) == 2]
        lat = np.array(pairs)
        out = []
        for l in range(self.nl):
            out.append(lat + l * self.nt)
            if l + 1 < self.nl:
                k = np.arange(self.nt) + l * self.nt
                out.append(np.column_stack([k, k + self.nt]))
        pairs = np.vstack(out)
        dist = np.linalg.norm(self.centroid[pairs[:, 0]] - self.centroid[pairs[:, 1]], axis=1)
        return pairs, dist
