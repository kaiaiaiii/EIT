"""Calibrate from existing chessboard photos; never opens a camera on import."""
from pathlib import Path
import argparse
import glob
import json
import numpy as np
import cv2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pattern',help='Quoted glob, e.g. calibration_photos/*.jpg')
    p.add_argument('--output',required=True)
    p.add_argument('--columns',type=int,default=6,help='Inner corners')
    p.add_argument('--rows',type=int,default=10,help='Inner corners')
    p.add_argument('--square-mm',type=float,required=True)
    args=p.parse_args()
    if min(args.columns,args.rows)<2 or args.square_mm<=0:raise ValueError('Invalid chessboard geometry')
    pattern=(args.columns,args.rows)
    template=np.zeros((args.columns*args.rows,3),np.float32)
    template[:,:2]=np.mgrid[:args.columns,:args.rows].T.reshape(-1,2)*args.square_mm
    objects=[];images=[];used=[];shape=None
    for name in sorted(glob.glob(args.pattern)):
        gray=cv2.imread(name,cv2.IMREAD_GRAYSCALE)
        if gray is None:raise OSError('Cannot read '+name)
        if shape is not None and gray.shape!=shape:raise ValueError('Calibration images must have equal resolution')
        shape=gray.shape
        ok,corners=cv2.findChessboardCorners(gray,pattern)
        if ok:
            corners=cv2.cornerSubPix(gray,corners,(11,11),(-1,-1),
                (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,0.001))
            objects.append(template.copy());images.append(corners);used.append(name)
    if len(images)<10:raise ValueError(f'Only {len(images)} valid views; use >=10 distinct board poses')
    error,matrix,dist,rot,trans=cv2.calibrateCamera(objects,images,shape[::-1],None,None)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    np.savetxt(out/'camera_matrix.csv',matrix,delimiter=',')
    np.savetxt(out/'camera_distortion.csv',dist,delimiter=',')
    np.savez(out/'poses.npz',rotation_vectors=np.array(rot),translation_vectors_mm=np.array(trans))
    (out/'calibration.json').write_text(json.dumps({'rms_reprojection_error_pixels':error,
        'resolution':list(shape[::-1]),'board_inner_corners':pattern,'square_mm':args.square_mm,'photos':used},indent=2))
    print('RMS reprojection error:',error,'px')

if __name__=='__main__':main()
