"""
data.py - training data for the learned reconstruction: FEM simulation, storage, on-the-fly samples.

Storage (directory, compatible with ../rekon/make_dataset.py for the 64N protocol):
    meta.npz        protocol (I, M, mask, exc, pattern, measurement), sensor (diameter, drive rings),
                    mesh name, rms_ref = rms of the used reference voltages, sigma_water
    shard_XXXX.npz  seed (n,), dv (n, nE, nM) float32 CLEAN difference matrix V(bubbles) - V(water)
                    (unused entries = 0), bubbles (n, 8, 4) x, y, z, r [m] (nan = no bubble)
Noise is not stored: every epoch draws new noise (random SNR) and a random sensor symmetry, so one
FEM solve gives many different training samples. The target (voxel gas fraction) is recomputed
from the bubble parameters, i.e. exact and independent of the FEM mesh.
"""
import os
from pathlib import Path

import numpy as np

from core.config import MESH_PRESETS, SensorConfig
from core.electrodes import Electrodes
from core.fem import CEMSolver
from core.mesh import Mesh
from core.patterns import Protocol
from forward.phantom import conductivity
from .voxels import array_to_bubbles, bubbles_to_array, sample_bubbles


def build_sensor(pattern="64N", measurement="single", diameter_mm=124.0, drive_rings=("mid", "top", "bottom")):
    cfg = SensorConfig(diameter=diameter_mm * 1e-3, drive_rings=tuple(drive_rings))
    cfg.validate()
    el = Electrodes.from_config(cfg)
    return cfg, el, Protocol.build(el, pattern, measurement, cfg.current)


def sensor_from_meta(meta):
    drive = tuple(str(meta["drive_rings"]).split(",")) if "drive_rings" in meta else ("mid", "top", "bottom")
    cfg, el, prot = build_sensor(str(meta["pattern"]), str(meta["measurement"]), float(meta["diameter"]), drive)
    if not np.array_equal(prot.mask, meta["mask"]):
        raise ValueError("protocol in meta.npz does not match the pattern string (code changed?)")
    if "I" in meta and not np.allclose(prot.I, meta["I"]):
        raise ValueError("excitation currents in meta.npz do not match the pattern string")
    return cfg, el, prot


# ----------------------------------------------------------------------------- simulation (worker pool)
_W = {}


def _init(opts):
    os.environ["OMP_NUM_THREADS"] = "1"
    cfg, el, prot = build_sensor(opts["pattern"], opts["measurement"], opts["diameter"], opts["drive_rings"])
    mesh = Mesh(el, cfg.length, MESH_PRESETS[opts["mesh"]])
    solver = CEMSolver(mesh, cfg.z_contact)
    _, U0 = solver.factorize(np.full(mesh.n_elem, cfg.sigma_water)).solve(prot.I)
    _W.update(cfg=cfg, el=el, prot=prot, mesh=mesh, solver=solver, V0=prot.full_matrix(U0), opts=opts)


def _sample(seed):
    w, o = _W, _W["opts"]
    cfg, prot = w["cfg"], w["prot"]
    rng = np.random.default_rng(seed)
    bubbles = sample_bubbles(cfg, w["el"], rng, (o["n_min"], o["n_max"]), (o["d_min"], o["d_max"]))
    sigma, _ = conductivity(w["mesh"], bubbles, cfg.sigma_water, cfg.sigma_gas)
    _, U = w["solver"].factorize(sigma).solve(prot.I)
    dv = (prot.full_matrix(U) - w["V0"]) * prot.mask
    return seed, dv.astype(np.float32), bubbles_to_array(bubbles)


def generate(out, n, pattern="64N", measurement="single", diameter=124.0, drive_rings=("mid", "top", "bottom"),
             mesh="inverse", n_min=1, n_max=5, d_min=8.0, d_max=30.0, seed=0, workers=None, shard=500, log=print):
    """Simulate n samples into directory `out` (resumable: seeds already stored are skipped)."""
    from multiprocessing import Pool
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    opts = dict(pattern=pattern, measurement=measurement, diameter=diameter, drive_rings=tuple(drive_rings),
                mesh=mesh, n_min=n_min, n_max=n_max, d_min=d_min, d_max=d_max)
    done = set()
    for f in sorted(out.glob("shard_*.npz")):
        done |= set(np.load(f)["seed"].tolist())
    seeds = [seed * 10_000_000 + i for i in range(n)]
    todo = [s for s in seeds if s not in done]
    k = len(list(out.glob("shard_*.npz")))

    _init(opts)
    prot = _W["prot"]
    np.savez(out / "meta.npz", mask=prot.mask, exc=prot.exc, I=prot.I, M=prot.M,
             groups=np.array([f"{g[0]}|{g[1]}|{g[2]}" for g in prot.groups]),
             pattern=pattern, measurement=measurement, mesh=mesh, diameter=diameter,
             drive_rings=",".join(drive_rings),
             rms_ref=float(np.sqrt(np.mean(_W["V0"][prot.mask] ** 2))),
             sigma_water=_W["cfg"].sigma_water, n_nodes=_W["mesh"].n_nodes,
             bubble_n=(n_min, n_max), bubble_d_mm=(d_min, d_max))
    log(f"{mesh} mesh: {_W['mesh'].summary()}")
    log(f"protocol '{pattern}'/{measurement}: {prot.n_exc} channels x {prot.M.shape[1]} measurements, "
        f"{prot.n_data} used\n{prot.describe()}")
    log(f"{len(done)} samples present, {len(todo)} to simulate -> {out}")
    if not todo:
        return out
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    import time
    t0, buf = time.time(), []
    with Pool(workers, initializer=_init, initargs=(opts,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_sample, todo, chunksize=4), 1):
            buf.append(r)
            if len(buf) == shard or i == len(todo):
                s, dv, b = zip(*buf)
                np.savez(out / f"shard_{k:04d}.npz", seed=np.array(s), dv=np.stack(dv), bubbles=np.stack(b))
                k, buf = k + 1, []
                el = time.time() - t0
                log(f"  {i}/{len(todo)}  {el/60:.1f} min elapsed, ~{el/i*(len(todo)-i)/60:.1f} min left")
    return out


def load_dir(path, limit=0):
    path = Path(path)
    meta = dict(np.load(path / "meta.npz"))
    shards = sorted(path.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shard_*.npz in {path}")
    dv, bub = [], []
    for f in shards:
        d = np.load(f)
        dv.append(d["dv"]); bub.append(d["bubbles"])
    dv, bub = np.concatenate(dv), np.concatenate(bub)
    if limit:
        dv, bub = dv[:limit], bub[:limit]
    return meta, dv, bub


# ----------------------------------------------------------------------------- noise / normalisation
def noise_std(rms_ref, snr_db):
    """Noise model of forward/simulate.py: std = rms(V_ref) 10^(-SNR/20) on each frame."""
    return rms_ref * 10 ** (-np.asarray(snr_db, dtype=float) / 20)


def add_noise(dv_full, rms_ref, mask, snr_db, rng):
    """Independent noise on reference and object frame -> sqrt(2) std on the difference."""
    noise = np.sqrt(2) * noise_std(rms_ref, snr_db) * rng.standard_normal(dv_full.shape)
    return (dv_full + noise * mask).astype(np.float32)


def network_input(dv_full, rms_ref, x_scale):
    """Relative difference voltages dV / rms(V_ref), divided by the global training scale x_scale.
    Dividing by the reference rms makes the input independent of the current amplitude and (to first
    order) of the water conductivity; unlike the paper we do NOT standardise per sample, because the
    amplitude of dV carries the gas volume."""
    return (dv_full / (rms_ref * x_scale)).astype(np.float32)


class EITDataset:
    """torch-style dataset: (noisy normalised input (nE, nM), target gas fraction (nz, ny, nx))."""

    def __init__(self, dv, bubbles, mask, rms_ref, grid, x_scale, snr=(40.0, 80.0), symmetries=(), seed=0,
                 fixed=False):
        self.dv, self.bub, self.grid = dv, bubbles, grid
        self.mask = mask.astype(np.float32)
        self.rms_ref, self.x_scale, self.snr = rms_ref, x_scale, snr
        self.sym = list(symmetries)
        self.inside = grid.inside().astype(np.float32)
        self.seed, self.fixed, self.epoch = seed, fixed, 0

    def __len__(self):
        return len(self.dv)

    def __getitem__(self, i):
        import torch
        # fixed=True (validation): identical noise every epoch; otherwise new noise/symmetry per epoch
        rng = np.random.default_rng((self.seed, i) if self.fixed else (self.seed, self.epoch, i))
        dv, b = self.dv[i], self.bub[i]
        if self.sym:
            S = self.sym[rng.integers(len(self.sym))]
            dv, b = S.voltages(dv), S.bubbles(b)
        dv = add_noise(dv, self.rms_ref, self.mask, rng.uniform(*self.snr), rng)
        x = network_input(dv, self.rms_ref, self.x_scale)
        y = self.grid.gas_fraction(array_to_bubbles(b)).astype(np.float32)   # gas / full voxel volume
        return torch.from_numpy(x), torch.from_numpy(y)
