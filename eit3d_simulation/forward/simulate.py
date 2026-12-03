"""
simulate.py - generate (noisy) measurements for the empty pipe (reference) and with bubbles.

Noise model: white Gaussian noise with standard deviation  rms(V_ref) * 10^(-SNR/20),
added independently to the reference and the object frame.
"""
from dataclasses import dataclass

import numpy as np

from core.fem import CEMSolver
from core.mesh import Mesh
from core.patterns import Protocol
from .phantom import conductivity


@dataclass
class Measurement:
    v_ref: np.ndarray          # noisy reference (homogeneous water)
    v_obj: np.ndarray          # noisy object frame (water + bubbles)
    v_ref_clean: np.ndarray
    v_obj_clean: np.ndarray
    noise_std: float
    sigma: np.ndarray          # true element conductivity on the forward mesh
    gas_frac: np.ndarray       # true gas fraction per forward-mesh element

    @property
    def dv(self):
        return self.v_obj - self.v_ref

    def save(self, path, protocol: Protocol):
        np.savez(path, v_ref=self.v_ref, v_obj=self.v_obj, exc=protocol.exc, I=protocol.I, mask=protocol.mask,
                 pattern=protocol.pattern, measurement=protocol.measurement, noise_std=self.noise_std)


def simulate(mesh: Mesh, protocol: Protocol, bubbles, sigma_water, sigma_gas, z_contact,
             snr_db=60.0, rng=None):
    rng = rng or np.random.default_rng(0)
    solver = CEMSolver(mesh, z_contact)
    _, U0 = solver.factorize(np.full(mesh.n_elem, sigma_water)).solve(protocol.I)
    sigma, frac = conductivity(mesh, bubbles, sigma_water, sigma_gas)
    _, U1 = solver.factorize(sigma).solve(protocol.I)
    v0, v1 = protocol.extract(U0), protocol.extract(U1)
    std = np.sqrt(np.mean(v0 ** 2)) * 10 ** (-snr_db / 20) if np.isfinite(snr_db) else 0.0
    return Measurement(v0 + std * rng.standard_normal(v0.shape), v1 + std * rng.standard_normal(v1.shape),
                       v0, v1, std, sigma, frac)
