"""Minimal NumPy data loader: rotation augmentation without another FEM solve.

Run in the project root:
  python examples/load_phantom_sample.py results/pilot/sample_000000 --rotation 3
No torch dependency; the new network/training loop is intentionally a later step.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from eit_fem.phantoms import augment_measurements, rotate_scene, rasterize


def load_sample(folder, rotation=0, include_phase=False):
    folder = Path(folder)
    cfg = json.loads((folder/'config_used.json').read_text())
    with np.load(folder/'normalized.npz', allow_pickle=False) as source:
        data = {key: source[key] for key in source.files}
    data = augment_measurements(cfg, data, rotation)
    rotated_cfg = rotate_scene(cfg, rotation)
    labels = rasterize(rotated_cfg)
    valid = data['valid_mask']
    features = [np.where(valid, data['amplitude_relative'], 0)]
    feature_masks = [valid]
    if include_phase:
        mask = data['phase_valid_mask']
        phase = data['phase_difference_rad']
        # Circular embedding with zero signal for zero change; carry the mask.
        features.extend([np.where(mask, np.sin(phase), 0), np.where(mask, np.cos(phase)-1, 0)])
        feature_masks.extend([mask, mask])
    info = json.loads((folder/'sample.json').read_text()) if (folder/'sample.json').exists() else {}
    return {'input': np.stack(features).astype(np.float32), 'input_mask': np.stack(feature_masks),
            'target': labels['phantom_fraction'][None], 'loss_weight': labels['dish_fraction'][None],
            'base_geometry_id': info.get('base_geometry_id'), 'split': info.get('split')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample'); parser.add_argument('--rotation', type=int, default=0)
    parser.add_argument('--phase', action='store_true')
    args = parser.parse_args()
    arrays = load_sample(args.sample, args.rotation, args.phase)
    for name, value in arrays.items():
        print(name, value.shape if isinstance(value, np.ndarray) else value)
