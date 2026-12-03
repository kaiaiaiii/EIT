"""Compatible FC parameter layout inferred from 119.pt, NOT a validated pipeline.

208 inputs and no learned output LayerNorm are established by tensor shapes.
Final activation and input normalization cannot be established from weights.
Caller must choose the output activation explicitly. The archived model.py
suggests ReLU, but it does not match this checkpoint. No automatic AP adapter.
"""
from pathlib import Path
import torch
from torch import nn

class RecoveredFC(nn.Module):
    def __init__(self, output_activation):
        super().__init__()
        if output_activation not in ('relu','identity'):
            raise ValueError('Explicitly choose relu or identity; training code is missing')
        channels=[208,128,128,1024,1024,4096]
        layers=[]
        for i,(a,b) in enumerate(zip(channels[:-1],channels[1:])):
            layers.append(nn.Linear(a,b))
            if i < 4:
                layers.extend([nn.LayerNorm(b),nn.ReLU()])
            elif output_activation=='relu':
                layers.append(nn.ReLU())
        self.model=nn.Sequential(*layers)

    def forward(self,x):
        return self.model(x)


def load(output_activation, device='cpu'):
    model=RecoveredFC(output_activation).double()
    weights=Path(__file__).with_name('fc_20230201_weights.pt')
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    return model.to(device).eval()
