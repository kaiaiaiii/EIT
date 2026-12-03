from pathlib import Path
import argparse
import importlib.metadata
import sys


def main():
    parser = argparse.ArgumentParser(description='Recovered EIT measurement and reconstruction project')
    commands = parser.add_subparsers(dest='command',required=True)
    commands.add_parser('doctor',help='Check software and assets, without opening hardware')
    p=commands.add_parser('demo',help='Run synthetic CSV evaluation + real-weight inference, no hardware')
    p.add_argument('--output',default='demo_output')
    p=commands.add_parser('evaluate',help='Convert Saleae CSV to amplitude/phase NPY')
    p.add_argument('csv',nargs='+');p.add_argument('--frequency',type=float,default=5000)
    p.add_argument('--threshold',type=float,default=0.05);p.add_argument('--transient',type=float,default=0.075)
    p=commands.add_parser('reconstruct',help='Reconstruct with an explicitly supplied homogeneous reference')
    p.add_argument('--reference',required=True);p.add_argument('--measurement',required=True)
    p.add_argument('--output',required=True);p.add_argument('--weights');p.add_argument('--device',default='cpu')
    p.add_argument('--batchnorm',choices=['eval','legacy_batch'],default='eval')
    p=commands.add_parser('measure',help='Measure reference + objects with configured hardware')
    p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--count',type=int,default=2)
    args=parser.parse_args()
    if args.command=='doctor':
        print('Python:',sys.version.split()[0])
        missing=[]
        for name in ('numpy','scipy','matplotlib','torch','pyserial','saleae'):
            try:
                print(name,importlib.metadata.version(name))
            except importlib.metadata.PackageNotFoundError:
                missing.append(name)
                print(name,'MISSING')
        for name in ('opencv-python','opencv-python-headless'):
            try:print(name,importlib.metadata.version(name))
            except importlib.metadata.PackageNotFoundError:pass
        if missing:
            return 1
        from .reconstruction import image_reconstruction
        image_reconstruction()
        print('ConvNet weights: loaded strictly; no hardware opened')
        return 0
    if args.command=='evaluate':
        from .evaluation import evaluate
        for path in args.csv:
            print(evaluate(path,args.frequency,threshold=args.threshold,transient_s=args.transient))
    elif args.command=='reconstruct':
        import numpy as np
        from .reconstruction import image_reconstruction,DEFAULT_WEIGHTS
        from .outputs import save_reconstruction
        r=image_reconstruction(args.weights or DEFAULT_WEIGHTS,args.device,batchnorm=args.batchnorm)
        r.run('homogeneous_image',np.load(args.reference,allow_pickle=False))
        y=r.run('meas',np.load(args.measurement,allow_pickle=False))
        save_reconstruction(y,args.output,vars(args))
        print(str(args.output)+'.npy')
    elif args.command=='measure':
        from .acquisition import run
        print(run(args.config,args.output,args.count))
    elif args.command=='demo':
        import numpy as np
        import tempfile
        from .synthetic import make_scan
        from .evaluation import evaluate
        from .reconstruction import image_reconstruction
        from .outputs import save_reconstruction
        out=Path(args.output).resolve()
        out.mkdir(parents=True,exist_ok=False)
        with tempfile.TemporaryDirectory() as tmp:
            arrays=[]
            for i,perturbation in enumerate((0.0,0.1)):
                raw,expected=make_scan(perturbation=perturbation)
                path=Path(tmp)/f'EIT_{i:04d}.csv'
                np.savetxt(path,raw,delimiter=',',header='Synthetic test data\ntime,16 analog channels',comments='')
                ap_path=evaluate(path,1000,output_dir=out)
                arrays.append(np.load(ap_path))
                if not np.allclose(arrays[-1][:,:,0],expected[:,:,0],atol=1e-5):
                    raise AssertionError('Synthetic amplitude test failed')
        r=image_reconstruction()
        r.run('homogeneous_image',arrays[0])
        y=r.run('meas',arrays[1])
        save_reconstruction(y,out/'synthetic_reconstruction',{'title':'Synthetic input: software test only',
                            'physical_validation':False,'batchnorm':'eval'})
        print('PASS: synthetic CSV -> (16,16,2) AP -> real-weight (64,64) inference')
        print(out)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
