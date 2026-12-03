"""Ayman November-2022 preprocessing and network inference, with validation."""
from pathlib import Path
import numpy as np
import torch
from .image_reconstruction_model import get_model

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / 'models' / 'convnet_20221130_weights.pt'


def keep_mask():
    # Exactly the archived 256-element boolean mask, expressed by row indices.
    rows = np.arange(16)[:, None]
    cols = np.arange(16)[None, :]
    return ~((cols == rows) | (cols == (rows+1)%16) | (cols == (rows-1)%16))


class image_reconstruction:
    def __init__(self, path=DEFAULT_WEIGHTS, device='cpu', *, batchnorm='eval'):
        if batchnorm not in ('eval', 'legacy_batch'):
            raise ValueError('batchnorm must be eval or legacy_batch')
        self.device = torch.device(device)
        self.remove_mask = torch.tensor(keep_mask().flatten(), device=self.device)
        self.reshape = (16, 13)
        self.model = get_model(path, self.device)
        self.batchnorm = batchnorm
        if batchnorm == 'legacy_batch':
            # Compatibility with original wrapper: per-image batch statistics.
            # Keep no mutable running statistics during this comparison mode.
            for layer in self.model.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.train()
                    layer.track_running_stats = False
        self.homogeneous_image = None

    @staticmethod
    def _validate(x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (16, 16, 2) or not np.isfinite(x).all():
            raise ValueError('Expected finite AP array with shape (16,16,2).')
        return x

    def norm(self, x):
        x = self._validate(x)
        tensor = torch.as_tensor(x[:, :, 0].copy(), dtype=torch.float64, device=self.device).flatten()
        tensor = tensor[self.remove_mask]
        sigma = tensor.std(unbiased=True)  # preserve archived torch.std convention
        if not torch.isfinite(sigma) or sigma <= torch.finfo(tensor.dtype).eps:
            raise ValueError('Difference data have zero/near-zero variance; reconstruction is undefined.')
        return ((tensor-tensor.mean())/sigma).reshape(self.reshape)

    def run(self, mode, x):
        x = self._validate(x)
        if mode == 'homogeneous_image':
            self.homogeneous_image = x.copy()
            return None
        if mode != 'meas':
            raise ValueError('Mode must be homogeneous_image or meas.')
        if self.homogeneous_image is None:
            raise ValueError('Set a homogeneous reference first.')
        tensor = self.norm(x-self.homogeneous_image)
        with torch.inference_mode():
            result = self.model(tensor.unsqueeze(0)).squeeze().cpu().numpy()
        if result.shape != (64, 64) or not np.isfinite(result).all():
            raise ValueError('Network returned invalid output.')
        return result
