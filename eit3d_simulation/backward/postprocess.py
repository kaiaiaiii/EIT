"""
postprocess.py - gas fraction from conductivity and quality metrics.

Maxwell's relation for non-conducting spheres dispersed in a conducting liquid:
    sigma_mix / sigma_water = 2 (1 - alpha) / (2 + alpha)   ->   alpha = 2 (sigma_w - sigma) / (2 sigma_w + sigma)
"""
import numpy as np


def maxwell_gas_fraction(sigma, sigma_water):
    a = 2 * (sigma_water - sigma) / (2 * sigma_water + sigma)
    return np.clip(a, 0.0, 1.0)


def maxwell_conductivity(alpha, sigma_water):
    """Inverse of maxwell_gas_fraction: mixture conductivity for gas fraction alpha."""
    alpha = np.clip(alpha, 0.0, 1.0)
    return sigma_water * 2 * (1 - alpha) / (2 + alpha)


def layer_profile(grid, values):
    """Volume-weighted mean per axial layer."""
    v = (values * grid.volume).reshape(grid.nl, grid.nt).sum(axis=1)
    return v / grid.volume.reshape(grid.nl, grid.nt).sum(axis=1)


def bubble_localisation(grid, gas_est, bubbles, search_radius=0.03, rel_threshold=0.3):
    """For every true bubble: gas-weighted centroid of nearby reconstructed parameters."""
    out = []
    thr = rel_threshold * gas_est.max() if gas_est.max() > 0 else np.inf
    for b in bubbles:
        near = (np.linalg.norm(grid.centroid - b.center, axis=1) < search_radius) & (gas_est > thr)
        if near.any():
            w = gas_est[near] * grid.volume[near]
            pos = (grid.centroid[near] * w[:, None]).sum(0) / w.sum()
            out.append((b, pos, np.linalg.norm(pos - b.center)))
        else:
            out.append((b, None, np.nan))
    return out


def metrics(grid, true_gas, est_gas, bubbles):
    roi_vol = grid.volume.sum()
    return dict(
        corr=float(np.corrcoef(true_gas, est_gas)[0, 1]) if est_gas.std() > 0 else np.nan,
        gas_volume_true=float(true_gas @ grid.volume),
        gas_volume_est=float(est_gas @ grid.volume),
        void_fraction_true=float(true_gas @ grid.volume / roi_vol),
        void_fraction_est=float(est_gas @ grid.volume / roi_vol),
        localisation=bubble_localisation(grid, est_gas, bubbles),
    )
