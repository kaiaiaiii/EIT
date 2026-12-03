"""
infer.py - load a trained TSS-ConvNet checkpoint and reconstruct measured / simulated data.

    rec = TSSReconstructor.load("runs/tss_64N3D/best.pt")
    rec.check_protocol(prot)                        # same excitation/measurement as in training?
    gas = rec(v_ref, v_obj, prot.mask)              # (nz, ny, nx) gas volume fraction

Input normalisation at inference: dV / rms(v_ref of THIS measurement) / x_scale. Using the measured
reference (instead of the simulated training reference) calibrates unknown current amplitude, gains
and the water conductivity, to first order.
"""
from pathlib import Path

import numpy as np

from .voxels import VoxelGrid


class TSSReconstructor:
    def __init__(self, model, ckpt):
        self.model, self.ckpt = model.eval(), ckpt
        g = ckpt["grid"]
        self.grid = VoxelGrid(g["R"], g["z0"], g["z1"], g["nxy"], g["nz"])
        self.x_scale, self.rms_ref = ckpt["x_scale"], ckpt["rms_ref"]

    @classmethod
    def load(cls, path, threads=None):
        import torch
        from .tss import TSSConvNet3D
        if threads:
            torch.set_num_threads(threads)
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = TSSConvNet3D(**ck["model_kw"])
        model.load_state_dict(ck["state"])
        return cls(model, ck)

    def check_protocol(self, prot):
        ck = self.ckpt
        ok = (np.array_equal(prot.mask, ck["mask"]) and prot.I.shape == ck["I"].shape
              and np.allclose(prot.I / prot.amp, ck["I"] / ck["amp"]))
        if not ok:
            raise ValueError(f"checkpoint was trained for pattern '{ck['pattern']}' / {ck['measurement']}, "
                             f"not '{prot.pattern}' / {prot.measurement}")

    def __call__(self, v_ref, v_obj, mask, calibrate=True):
        """Masked measurement vectors (Protocol.extract order) -> gas fraction volume (nz, ny, nx)."""
        import torch
        dv = np.zeros(mask.shape, dtype=np.float32)
        dv[mask] = v_obj - v_ref
        rms = float(np.sqrt(np.mean(np.asarray(v_ref) ** 2))) if calibrate else self.rms_ref
        x = torch.from_numpy(dv / (rms * self.x_scale))[None]
        with torch.no_grad():
            return self.model(x)[0].numpy().astype(float)
