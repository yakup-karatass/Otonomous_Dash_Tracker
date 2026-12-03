"""Calibrated BGR camera-to-BEV preprocessing for the oval scenario.

Calibration is supplied explicitly: changing camera pose, image size or road
plane requires a new calibration. Pixel coordinates use x right, y down; BEV
far field is at the top. No distance scale is inferred from the image.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BevCalibration:
    image_size: tuple  # (width, height) of the calibrated camera frame
    bev_size: tuple  # (width, height)
    camera_points: tuple  # four corresponding road-plane points, in pixels
    bev_points: tuple
    xm_per_pix: float
    ym_per_pix: float
    lane_width_px: float

    def matrices(self):
        src = np.asarray(self.camera_points, dtype=np.float32)
        dst = np.asarray(self.bev_points, dtype=np.float32)
        if src.shape != (4, 2) or dst.shape != (4, 2):
            raise ValueError('calibration requires four 2D point pairs')
        if not np.isfinite(src).all() or not np.isfinite(dst).all():
            raise ValueError('calibration points must be finite')
        if any(int(v) <= 0 for v in (*self.image_size, *self.bev_size)):
            raise ValueError('image sizes must be positive')
        if any(not np.isfinite(v) or v <= 0 for v in
               (self.xm_per_pix, self.ym_per_pix, self.lane_width_px)):
            raise ValueError('calibration scales must be finite and positive')
        matrix = cv2.getPerspectiveTransform(src, dst)
        if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
            raise ValueError('degenerate homography')
        return matrix, np.linalg.inv(matrix)


class BevPreprocessor:
    """Return raw and enhanced BGR BEV images and a valid-road-plane mask."""
    def __init__(self, calibration, strength=1.8, near_strength=0.35,
                 clahe_clip=2.8):
        self.calibration = calibration
        self.M, self.M_inv = calibration.matrices()
        if not (0 <= near_strength <= strength <= 3):
            raise ValueError('require 0 <= near_strength <= strength <= 3')
        w, h = calibration.bev_size
        self.weights = np.linspace(strength, near_strength, h, dtype=np.float32)[:, None, None]
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        source_mask = np.zeros((calibration.image_size[1], calibration.image_size[0]), np.uint8)
        cv2.fillConvexPoly(source_mask, np.rint(calibration.camera_points).astype(np.int32), 255)
        self.valid_mask = cv2.warpPerspective(source_mask, self.M, (w, h), flags=cv2.INTER_NEAREST)

    def process(self, frame_bgr):
        if frame_bgr.dtype != np.uint8 or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError('expected uint8 BGR image')
        if (frame_bgr.shape[1], frame_bgr.shape[0]) != tuple(self.calibration.image_size):
            raise ValueError('frame size differs from camera calibration')
        raw = cv2.warpPerspective(frame_bgr, self.M, self.calibration.bev_size,
                                  flags=cv2.INTER_CUBIC)
        denoised = cv2.GaussianBlur(raw, (3, 3), 0.5)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
        sharpened = enhanced.astype(np.float32) + self.weights * (
            enhanced.astype(np.float32) - blurred.astype(np.float32))
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        sharpened[self.valid_mask == 0] = 0
        return {'bev_raw': raw, 'bev_enhanced': sharpened,
                'valid_mask': self.valid_mask.copy(), 'camera_bgr': frame_bgr,
                'homography': self.M}
