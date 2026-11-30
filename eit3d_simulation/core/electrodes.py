"""
electrodes.py - electrode layout derived from the SensorConfig.

All electrodes are rectangular patches on the pipe wall (width along the circumference,
height along z). Index order: middle ring, top ring, bottom ring (see config.py).
"""
from dataclasses import dataclass

import numpy as np

from .config import SensorConfig


@dataclass
class Electrodes:
    angle: np.ndarray        # (L,) centre angle [rad]
    z: np.ndarray            # (L,) centre height [m]
    ring: np.ndarray         # (L,) ring index into `rings`
    rings: list              # list[RingSpec]
    radius: float
    half_angle: float        # half electrode width as angle [rad]
    half_height: float       # half electrode height [m]

    @classmethod
    def from_config(cls, cfg: SensorConfig):
        ang, z, ring = [], [], []
        for q, r in enumerate(cfg.rings):
            a = r.angle_offset + 2 * np.pi * np.arange(r.n_electrodes) / r.n_electrodes
            ang.append(np.mod(a, 2 * np.pi)); z.append(np.full(r.n_electrodes, r.z)); ring.append(np.full(r.n_electrodes, q))
        return cls(np.concatenate(ang), np.concatenate(z), np.concatenate(ring), cfg.rings,
                   cfg.radius, cfg.el_width / (2 * cfg.radius), cfg.el_height / 2)

    @property
    def n(self):
        return len(self.angle)

    def ring_indices(self, name_or_index):
        q = name_or_index if isinstance(name_or_index, int) else [r.name for r in self.rings].index(name_or_index)
        return np.flatnonzero(self.ring == q)

    def positions(self):
        """Cartesian centre of every electrode, shape (L, 3)."""
        return np.column_stack([self.radius * np.cos(self.angle), self.radius * np.sin(self.angle), self.z])

    def edge_angles(self):
        """Left/right edges of all electrodes (mod 2 pi) - the mesh puts boundary nodes there."""
        return np.mod(np.concatenate([self.angle - self.half_angle, self.angle + self.half_angle]), 2 * np.pi)
