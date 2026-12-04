"""
common.py - shared pieces of the learned 3D reconstruction.

Reuses the FEM forward model of ../eit3d_simulation (core/, forward/) unchanged.

Network input  : 64 x 64 matrix of difference voltages  V[excitation k, measurement m]
                 (protocol 64N / single by default), entries touching a current-carrying electrode = 0,
                 divided by rms(v_ref) -> dimensionless relative change, independent of current amplitude
                 and (to first order) of the water conductivity.
Network output : gas volume fraction on a Cartesian voxel grid around the electrode rings
                 (nxy x nxy x nz, voxels outside the pipe are always 0).
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "eit3d_simulation"
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

from core.config import MESH_PRESETS, SensorConfig  # noqa: E402
from core.electrodes import Electrodes  # noqa: E402
from core.patterns import Protocol  # noqa: E402
from forward.phantom import Bubble, random_bubbles  # noqa: E402


# ----------------------------------------------------------------------------- sensor
def build_sensor(pattern="64N", measurement="single", diameter_mm=124.0, length=None):
    cfg = SensorConfig(diameter=diameter_mm * 1e-3)
    if length:
        cfg.length = float(length)
    cfg.validate()
    el = Electrodes.from_config(cfg)
    prot = Protocol.build(el, pattern, measurement, cfg.current)
    return cfg, el, prot


def ring_z(el):
    return np.array([r.z for r in el.rings])


# ----------------------------------------------------------------------------- voxel grid
@dataclass
class VoxelGrid:
    """Cartesian voxels covering the pipe cross-section and the axial ROI [z0, z1]."""
    R: float
    z0: float
    z1: float
    nxy: int = 32
    nz: int = 32

    @classmethod
    def for_sensor(cls, cfg, el, nxy=32, nz=32, z_margin=0.03):
        zr = ring_z(el)
        return cls(cfg.radius, zr.min() - z_margin, zr.max() + z_margin, nxy, nz)

    @property
    def shape(self):
        return (self.nz, self.nxy, self.nxy)      # (z, y, x) - torch convention D, H, W

    @property
    def dxy(self):
        return 2 * self.R / self.nxy

    @property
    def dz(self):
        return (self.z1 - self.z0) / self.nz

    def axes(self):
        x = -self.R + self.dxy * (np.arange(self.nxy) + 0.5)
        z = self.z0 + self.dz * (np.arange(self.nz) + 0.5)
        return x, x.copy(), z

    def centers(self):
        """Voxel centres, shape (nz, ny, nx, 3)."""
        x, y, z = self.axes()
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        return np.stack([X, Y, Z], axis=-1)

    def inside(self):
        """Fraction of each voxel inside the pipe (sub-sampled), shape (nz, ny, nx)."""
        x, y, _ = self.axes()
        s = (np.arange(4) + 0.5) / 4 - 0.5
        xs = (x[:, None] + s[None] * self.dxy).ravel()
        X, Y = np.meshgrid(xs, xs, indexing="xy")
        f = (np.hypot(X, Y) <= self.R).reshape(self.nxy, 4, self.nxy, 4).mean(axis=(1, 3))
        return np.broadcast_to(f, self.shape).copy()

    @property
    def voxel_volume(self):
        return self.dxy ** 2 * self.dz

    def gas_fraction(self, bubbles, n_sub=4):
        """Exact-ish gas volume fraction per voxel (n_sub^3 sample points per voxel)."""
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


# ----------------------------------------------------------------------------- phantoms
def sample_bubbles(cfg, el, rng, n_range=(1, 5), d_range_mm=(8.0, 30.0), z_extra=0.01):
    """Random non-overlapping bubbles; number uniform in n_range, diameter uniform in d_range."""
    zr = ring_z(el)
    n = int(rng.integers(n_range[0], n_range[1] + 1))
    for _ in range(50):
        try:
            return random_bubbles(cfg.radius, n, d_range_mm[0] / 2e3, d_range_mm[1] / 2e3,
                                  (zr.min() - z_extra, zr.max() + z_extra), rng)
        except RuntimeError:
            n = max(1, n - 1)
    raise RuntimeError("could not place bubbles")


def sample_rig_spheres(rng, n=3, d_range_mm=(22.0, 28.0), r_max=0.050, z_range=(-0.135, 0.115), gap=0.002):
    """Phantoms of the robot test rig: n non-conducting spheres (d = 25 mm in the rig) hanging below deflection
    modules that stay within r_max of the pipe axis (centre radius uniform over the disc), heights uniform in
    z_range (calibrated range of Dataset1: -117 ... +77 mm), no overlap."""
    out = []
    for _ in range(10000):
        if len(out) == n:
            return out
        r = rng.uniform(*d_range_mm) / 2e3
        rho, phi = r_max * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        c = np.array([rho * np.cos(phi), rho * np.sin(phi), rng.uniform(*z_range)])
        if all(np.linalg.norm(c - b.center) > r + b.radius + gap for b in out):
            out.append(Bubble(c, r))
    raise RuntimeError("could not place rig spheres")


def bubbles_to_array(bubbles, n_max=8):
    """(n_max, 4) array x, y, z, r [m]; unused rows = nan (for storage in npz)."""
    a = np.full((n_max, 4), np.nan)
    for i, b in enumerate(bubbles[:n_max]):
        a[i] = [*b.center, b.radius]
    return a


def array_to_bubbles(a):
    return [Bubble(np.array(r[:3]), float(r[3])) for r in a if np.isfinite(r[3])]


# ----------------------------------------------------------------------------- sensor symmetries
class Symmetry:
    """Symmetry transform of the sensor: rotation by `rot` x 2 pi / gcd(ring sizes), optional mirror
    y -> -y, optional flip z -> -z (top <-> bottom ring). Acts consistently on
      - the voltage matrix:  V'[sigma(k), pi(m)] = sign_k V[k, m]
      - the bubbles (rotated / mirrored centres)
    Only valid if the excitation pattern is mapped onto itself (checked, else ValueError)."""

    def __init__(self, el, exc, rot=0, mirror=False, flip=False):
        n_sym = np.gcd.reduce([r.n_electrodes for r in el.rings])
        self.alpha = 2 * np.pi * rot / n_sym
        self.mirror, self.flip = mirror, flip
        # electrode permutation by geometry: transformed position -> nearest electrode
        ang = el.angle * (-1 if mirror else 1) + self.alpha
        z = -el.z if flip else el.z
        perm = np.empty(el.n, dtype=int)
        for l in range(el.n):
            d = np.abs(np.angle(np.exp(1j * (el.angle - ang[l])))) + 10 * np.abs(el.z - z[l])
            perm[l] = int(np.argmin(d))
        if len(set(perm)) != el.n or np.min(np.abs(np.angle(np.exp(1j * (el.angle[perm] - ang))))) > 1e-6:
            raise ValueError("electrode layout not symmetric under this transform")
        self.perm = perm
        lookup = {tuple(p): k for k, p in enumerate(exc)}
        self.exc_map, self.exc_sign = np.empty(len(exc), dtype=int), np.empty(len(exc))
        for k, (a, b) in enumerate(exc):
            if (perm[a], perm[b]) in lookup:
                self.exc_map[k], self.exc_sign[k] = lookup[(perm[a], perm[b])], 1.0
            elif (perm[b], perm[a]) in lookup:
                self.exc_map[k], self.exc_sign[k] = lookup[(perm[b], perm[a])], -1.0
            else:
                raise ValueError("excitation pattern not invariant under this transform")

    def voltages(self, V):
        """V (..., nE, nM) with single-ended measurements (nM = number of electrodes)."""
        out = np.empty_like(V)
        out[..., self.exc_map, :] = V * self.exc_sign[:, None]
        res = np.empty_like(out)
        res[..., self.perm] = out
        return res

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
        """(n, 4) bubble array (x, y, z, r)."""
        out = arr.copy()
        out[:, :3] = self.points(arr[:, :3])
        return out


def all_symmetries(el, exc):
    """All valid transforms (rotations x mirror x flip); empty list -> no augmentation possible."""
    n_sym = np.gcd.reduce([r.n_electrodes for r in el.rings])
    out = []
    for rot in range(n_sym):
        for mirror in (False, True):
            for flip in (False, True):
                try:
                    out.append(Symmetry(el, exc, rot, mirror, flip))
                except ValueError:
                    pass
    return out


# ----------------------------------------------------------------------------- data <-> network input
def to_matrix(vec, mask):
    """Masked measurement vector (Protocol.extract order) -> full (nE, nM) matrix with zeros."""
    out = np.zeros(mask.shape, dtype=np.float32)
    out[mask] = vec
    return out


def add_noise(dv_full, rms_ref, mask, snr_db, rng):
    """White noise as in forward/simulate.py: std = rms(v_ref) 10^(-SNR/20), independent on
    reference and object frame -> sqrt(2) on the difference."""
    std = rms_ref * 10 ** (-np.asarray(snr_db) / 20)
    std = np.reshape(std, (-1,) + (1,) * (dv_full.ndim - 1)) if np.ndim(snr_db) else std
    noise = np.sqrt(2) * std * rng.standard_normal(dv_full.shape)
    return (dv_full + noise * mask).astype(np.float32)


def normalise(dv_full, rms_ref):
    """Relative difference voltages (dimensionless)."""
    return (dv_full / rms_ref).astype(np.float32)
