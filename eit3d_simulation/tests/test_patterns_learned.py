#!/usr/bin/env python3
"""
Consistency tests for the 3D excitation patterns and the learned reconstruction.
Run with   python tests/test_patterns_learned.py      (or pytest, if installed).
The FEM test uses the 'fast' mesh (~10 s); the network test needs torch.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import MESH_PRESETS, SensorConfig  # noqa: E402
from core.electrodes import Electrodes  # noqa: E402
from core.patterns import Protocol  # noqa: E402

EL = Electrodes.from_config(SensorConfig())


def test_protocol_invariants():
    for pat in ["64N", "64NC", "64N3D", "64NC3D", "through", "through0", "skew45", "top-bottom@90",
                "mid-top@0", "trig4", "trig2:top-mid", "64N+trig4"]:
        for meas in ["single", "adjacent"]:
            p = Protocol.build(EL, pat, meas, 1e-3)
            assert np.allclose(p.I.sum(axis=0), 0, atol=1e-15), pat                       # charge conservation
            assert np.allclose(np.clip(p.I, 0, None).sum(axis=0), 1e-3), pat              # same total current
            active = np.abs(p.I) > 1e-12
            M_touch = np.abs(p.M) > 1e-12 if meas == "adjacent" else np.eye(EL.n, dtype=bool)
            for k in range(p.n_exc):                                                      # mask: no current electrode
                assert not np.any(M_touch[active[:, k]][:, p.mask[k]]), pat
            assert sum(b - a for _, a, b in p.groups) == p.n_exc


def test_backward_compatible_order():
    """Old pattern strings must give the same channels as before (stored datasets stay valid)."""
    p = Protocol.build(EL, "64N+axial", "single", 1e-3)
    assert p.exc[0].tolist() == [0, 1] and p.exc[31].tolist() == [31, 0] and p.exc[32].tolist() == [32, 33]
    assert p.exc[64].tolist() == [32, 0] and p.exc[80].tolist() == [48, 0]            # axial: top, then bottom
    assert p.n_exc == 96


def test_cross_ring_geometry():
    p = Protocol.build(EL, "through", "single", 1e-3)
    a, b = p.exc[:, 0], p.exc[:, 1]
    assert np.all(EL.ring[a] == 1) and np.all(EL.ring[b] == 2)                         # top -> bottom
    dphi = np.angle(np.exp(1j * (EL.angle[b] - EL.angle[a])))
    assert np.allclose(np.abs(dphi), np.pi)                                             # diametrically opposite


def test_symmetries():
    from learned.symmetry import all_symmetries
    expect = {"64N": 64, "64N3D": 64, "skew45": 32}
    for pat, n in expect.items():
        p = Protocol.build(EL, pat, "single", 1e-3)
        syms = all_symmetries(EL, p)
        assert len(syms) == n, (pat, len(syms))
        V = np.random.default_rng(0).standard_normal(p.mask.shape) * p.mask
        for S in syms[:8]:
            assert np.array_equal(S.voltages(V) != 0, p.mask)                           # mask preserved


def test_symmetry_matches_fem():
    from core.fem import CEMSolver
    from core.mesh import Mesh
    from forward.phantom import Bubble, conductivity
    from learned.symmetry import Symmetry
    from learned.voxels import array_to_bubbles, bubbles_to_array
    cfg = SensorConfig()
    p = Protocol.build(EL, "64N3D", "single", cfg.current)
    mesh = Mesh(EL, cfg.length, MESH_PRESETS["fast"])
    sol = CEMSolver(mesh, cfg.z_contact)
    V0 = p.full_matrix(sol.factorize(np.full(mesh.n_elem, cfg.sigma_water)).solve(p.I)[1])

    def sim(arr):
        s, _ = conductivity(mesh, array_to_bubbles(arr), cfg.sigma_water, cfg.sigma_gas)
        return (p.full_matrix(sol.factorize(s).solve(p.I)[1]) - V0) * p.mask
    b = bubbles_to_array([Bubble(np.array([0.025, 0.01, 0.03]), 0.012)])
    dv = sim(b)
    S = Symmetry(EL, p, rot=5, mirror=True, flip=True)
    err = np.linalg.norm(S.voltages(dv) - sim(S.bubbles(b))) / np.linalg.norm(dv)
    assert err < 0.03, err                                    # only mesh asymmetry remains


def test_voxel_gas_volume():
    from forward.phantom import Bubble
    from learned.voxels import VoxelGrid
    g = VoxelGrid.for_sensor(SensorConfig(), EL, 32, 32)
    b = Bubble(np.array([0.01, -0.02, 0.0]), 0.01)
    vol = g.gas_fraction([b]).sum() * g.voxel_volume
    assert abs(vol / (4 / 3 * np.pi * b.radius ** 3) - 1) < 0.05


def test_network_shapes():
    try:
        import torch
    except ImportError:
        print("  (torch not installed - skipped)")
        return
    from learned.tss import TSSConvNet3D
    torch.set_num_threads(2)
    for shape in [(64, 64), (112, 64), (9, 32)]:
        m = TSSConvNet3D(shape, (16, 16, 16), dec=((16, 0.9, 2), (8, 1.0, 2)), stem=(8, 8, 16),
                         enc=((16, 0.9, 1), (16, 1.0, 0.5)), lift_ch=8, latent_ch=8).eval()
        with torch.no_grad():
            y = m(torch.randn(2, *shape))
        assert y.shape == (2, 16, 16, 16) and float(y.min()) >= 0 and float(y.max()) <= 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
