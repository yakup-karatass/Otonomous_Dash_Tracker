"""Optional synthetic weather transforms for offline OpenCV benchmarking."""
from functools import lru_cache

import cv2
import numpy as np

VALID_MODES = ("normal", "night", "fog", "glare")
_rng = np.random.default_rng(42)


@lru_cache(maxsize=4)
def _fog_transmission(h):
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    return np.exp(-2.2 * (1.0 - 0.75 * ys))


@lru_cache(maxsize=4)
def _glare_maps(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    blob = np.exp(-((xx - 0.72 * w) ** 2 + (yy - 0.52 * h) ** 2) / (0.28 * w) ** 2)
    return (1.1 * blob + 0.5 * cv2.GaussianBlur(blob, (0, 0), 0.12 * w))[..., None]


def apply_synthetic_weather(img, mode="normal"):
    """Return an RGB image with an optional benchmark weather effect."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    if mode == "normal":
        return img
    f = img.astype(np.float32) / 255.0
    if mode == "night":
        f = np.power(f, 2.2) * 0.35 + _rng.normal(0, 0.012, f.shape)
    elif mode == "fog":
        t = _fog_transmission(f.shape[0])
        f = f * t + 0.82 * (1.0 - t)
    else:
        f = f * 0.85 + _glare_maps(*f.shape[:2])
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)
