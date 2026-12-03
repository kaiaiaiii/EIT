from pathlib import Path
import json
import numpy as np


def save_reconstruction(y, stem, metadata):
    import matplotlib.pyplot as plt
    stem = Path(stem)
    stem.parent.mkdir(parents=True,exist_ok=True)
    np.save(str(stem)+'.npy',y)
    np.savetxt(str(stem)+'.csv',y,delimiter=',')
    Path(str(stem)+'.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    fig,axis = plt.subplots(figsize=(5,4),constrained_layout=True)
    im = axis.imshow(y,cmap='plasma')
    axis.set(title=metadata.get('title','Reconstruction (network output)'),xlabel='Pixel',ylabel='Pixel')
    fig.colorbar(im,ax=axis)
    fig.savefig(str(stem)+'.png',dpi=160)
    plt.close(fig)
