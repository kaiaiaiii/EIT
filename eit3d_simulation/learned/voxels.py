"""
voxels.py - Cartesian voxel grid of the network output and bubble <-> array helpers.

The network predicts the gas volume fraction on a regular grid (nz, ny, nx) that covers the pipe
cross-section [-R, R]^2 and the axial region of interest [z0, z1] around the electrode rings.
A regular grid (instead of the FEM prisms of backward/param_grid.py) is needed for convolutions
and FFTs. Voxels that are cut by the pipe wall carry their inside fraction (VoxelGrid.inside),
used as a weight in loss and metrics; voxels outside the pipe are forced to zero.
"""
from dataclasses import dataclass

import numpy as np

from forward.phantom import Bubble, random_bubbles


@dataclass
class VoxelGrid:
    R: float
    z0: float
    z1: float
    nxy: int = 32
    nz: int = 32

    @classmethod
    def for_sensor(cls, cfg, el, nxy=32, nz=32, z_margin=0.03):
        zr = np.array([r.z for r in el.rings])
        return cls(cfg.radius, zr.min() - z_margin, zr.max() + z_margin, nxy, nz)

    @property
    def shape(self):
        return (self.nz, self.nxy, self.nxy)          # (z, y, x) = torch (D, H, W)

    @property
    def dxy(self):
        return 2 * self.R / self.nxy

    @property
    def dz(self):
        return (self.z1 - self.z0) / self.nz

    @property
    def voxel_volume(self):
        return self.dxy ** 2 * self.dz

    def axes(self):
        x = -self.R + self.dxy * (np.arange(self.nxy) + 0.5)
        z = self.z0 + self.dz * (np.arange(self.nz) + 0.5)
        return x, x.copy(), z

    def centers(self):
        """Voxel centres (nz, ny, nx, 3)."""
        x, y, z = self.axes()
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        return np.stack([X, Y, Z], axis=-1)

    def inside(self, n_sub=4):
        """Fraction of each voxel inside the pipe (n_sub^2 sub-samples), (nz, ny, nx)."""
        x, _, _ = self.axes()
        s = (np.arange(n_sub) + 0.5) / n_sub - 0.5
        xs = (x[:, None] + s[None] * self.dxy).ravel()
        X, Y = np.meshgrid(xs, xs, indexing="xy")
        f = (np.hypot(X, Y) <= self.R).reshape(self.nxy, n_sub, self.nxy, n_sub).mean(axis=(1, 3))
        return np.broadcast_to(f, self.shape).copy()

    def gas_fraction(self, bubbles, n_sub=4):
        """Gas volume fraction per voxel (n_sub^3 sample points per voxel), (nz, ny, nx)."""
        out = np.zeros(self.shape)
        x, y, z = self.axes()
        s = (np.arange(n_sub) + 0.5) / n_sub - 0.5
        for b in bubbles:
            cx, cy, cz = b.center
            ix = np.flatnonzero(np.abs(x - cx) < b.radius + self.dxy)
            iy = np.flatnonzero(np.abs(y - cy) < b.radius + self.dxy)
            iz = np.flatnonzero(np.abs(z - cz) < b.radius + self.dz)
            if not (len(ix) and len(iy) and len(iz)):
                continue
            px = (x[ix, None] + s * self.dxy).ravel()
            py = (y[iy, None] + s * self.dxy).ravel()
            pz = (z[iz, None] + s * self.dz).ravel()
            Z, Y, X = np.meshgrid(pz, py, px, indexing="ij")
            ins = ((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2) < b.radius ** 2
            f = ins.reshape(len(iz), n_sub, len(iy), n_sub, len(ix), n_sub).mean(axis=(1, 3, 5))
            out[np.ix_(iz, iy, ix)] = np.maximum(out[np.ix_(iz, iy, ix)], f)
        return out

    def sample(self, vol, pts):
        """Nearest-voxel lookup of vol (nz, ny, nx) at points (n, 3); nan outside the grid."""
        pts = np.atleast_2d(pts)
        i = np.floor((pts[:, 0] + self.R) / self.dxy).astype(int)
        j = np.floor((pts[:, 1] + self.R) / self.dxy).astype(int)
        k = np.floor((pts[:, 2] - self.z0) / self.dz).astype(int)
        ok = (i >= 0) & (i < self.nxy) & (j >= 0) & (j < self.nxy) & (k >= 0) & (k < self.nz)
        out = np.full(len(pts), np.nan)
        out[ok] = vol[k[ok], j[ok], i[ok]]
        return out

    def to_params(self, vol, grid, n_sub=3):
        """Average a voxel field onto the prisms of a backward.ParamGrid (for comparable metrics)."""
        c = self.centers().reshape(-1, 3)
        s = ((np.arange(n_sub) + 0.5) / n_sub - 0.5)
        off = np.stack(np.meshgrid(s * self.dxy, s * self.dxy, s * self.dz, indexing="ij"), -1).reshape(-1, 3)
        pts = (c[:, None] + off[None]).reshape(-1, 3)
        val = np.repeat(vol.ravel(), len(off))
        idx = grid.locate(pts)
        ok = (idx >= 0) & (np.hypot(pts[:, 0], pts[:, 1]) <= self.R)
        num = np.bincount(idx[ok], val[ok], minlength=grid.n)
        den = np.bincount(idx[ok], minlength=grid.n)
        return np.where(den > 0, num / np.maximum(den, 1), 0.0)


# ----------------------------------------------------------------------------- phantoms
def sample_bubbles(cfg, el, rng, n_range=(1, 5), d_range_mm=(8.0, 30.0), z_extra=0.01):
    """Random non-overlapping bubbles: number uniform in n_range, diameter uniform in d_range,
    centres between the outer rings (+- z_extra)."""
    zr = np.array([r.z for r in el.rings])
    n = int(rng.integers(n_range[0], n_range[1] + 1))
    for _ in range(50):
        try:
            return random_bubbles(cfg.radius, n, d_range_mm[0] / 2e3, d_range_mm[1] / 2e3,
                                  (zr.min() - z_extra, zr.max() + z_extra), rng)
        except RuntimeError:
            n = max(1, n - 1)
    raise RuntimeError("could not place bubbles")


def bubbles_to_array(bubbles, n_max=8):
    """(n_max, 4) array x, y, z, r [m]; unused rows = nan (fixed shape for npz storage)."""
    a = np.full((n_max, 4), np.nan)
    for i, b in enumerate(bubbles[:n_max]):
        a[i] = [*b.center, b.radius]
    return a


def array_to_bubbles(a):
    return [Bubble(np.array(r[:3]), float(r[3])) for r in a if np.isfinite(r[3])]
