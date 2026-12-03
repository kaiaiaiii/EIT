"""Optional webcam, explicitly opened by the measurement runner."""
from pathlib import Path
import numpy as np

class Camera:
    def __init__(self, index=0, calibration_dir=None, resolution=(3840,2160)):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap.release()
            raise OSError(f'Cannot open webcam {index}')
        self.matrix = self.dist = None
        try:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, -7)
            if calibration_dir:
                folder = Path(calibration_dir)
                self.matrix = np.loadtxt(folder/'camera_matrix.csv', delimiter=',')
                self.dist = np.loadtxt(folder/'camera_distortion.csv', delimiter=',')
                if self.matrix.shape != (3,3) or not np.isfinite(self.matrix).all() or not np.isfinite(self.dist).all():
                    raise ValueError('Invalid camera calibration')
            self.resolution = tuple(resolution)
        except BaseException:
            self.close()
            raise

    def snapshot(self, path):
        cv2 = self.cv2
        # Discard initial stale/exposure-adjusting frames; no extra camera object.
        for _ in range(5):
            ok, image = self.cap.read()
            if not ok or image is None:
                raise OSError('Camera did not deliver a frame')
        h, w = image.shape[:2]
        if self.matrix is not None:
            if (w,h) != self.resolution:
                raise ValueError(f'Camera returned {(w,h)}, expected calibration resolution {self.resolution}')
            matrix, roi = cv2.getOptimalNewCameraMatrix(self.matrix,self.dist,(w,h),1,(w,h))
            image = cv2.undistort(image,self.matrix,self.dist,None,matrix)
            x,y,w,h = roi
            if w <= 0 or h <= 0:
                raise ValueError('Empty calibrated camera ROI')
            image = image[y:y+h,x:x+w]
        image = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if not cv2.imwrite(str(path),image):
            raise OSError(f'Cannot save image: {path}')
        return Path(path)

    def close(self):
        self.cap.release()
