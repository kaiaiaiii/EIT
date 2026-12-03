"""Extract a tensor-only state_dict from an archived Ayman training checkpoint.

Uses restricted torch loading with the specific NumPy types found in the
provided files. Does not fall back to unrestricted pickle execution.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint');p.add_argument('output')
    args=p.parse_args()
    source=Path(args.checkpoint);output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    # NumPy 2 renamed these internals; saved checkpoints still use their old paths.
    core=np._core if hasattr(np,'_core') else np.core
    allowed=[(core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct'),
             (core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.ndarray,np.dtype,
             type(np.dtype('float64'))]
    with torch.serialization.safe_globals(allowed):
        checkpoint=torch.load(source,map_location='cpu',weights_only=True)
    state=checkpoint['model']
    if not state or not all(isinstance(v,torch.Tensor) for v in state.values()):
        raise ValueError('Expected tensor-only model state_dict')
    torch.save(state,output)
    metadata={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'epoch':int(checkpoint['epoch']),'shapes':{k:list(v.shape) for k,v in state.items()}}
    output.with_suffix(output.suffix+'.json').write_text(json.dumps(metadata,indent=2))

if __name__=='__main__':main()
