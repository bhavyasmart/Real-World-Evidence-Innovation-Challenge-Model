from __future__ import annotations

import warnings

import cv2
import numpy as np
from skimage import morphology

warnings.filterwarnings("ignore", category=FutureWarning, module="skimage")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*deprecated since version 0.26.*")


def tissue_mask(thumb: np.ndarray, mpp_thumb: float, min_object_mm2: float = 0.05) -> np.ndarray:
    """Boolean tissue mask on a low-zoom thumbnail (Otsu on saturation + morphology)."""
    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    sat = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    t, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = float(np.clip(t, 8, 60))
    mask = (sat > t) & (gray < 235)
    px_um = max(mpp_thumb, 1e-6)
    min_px = max(16, int(min_object_mm2 * 1e6 / (px_um ** 2)))
    r = max(1, int(round(10.0 / px_um)))          # ~10 micrometre structuring element
    mask = morphology.binary_closing(mask, morphology.disk(min(r, 15)))
    mask = morphology.remove_small_objects(mask, min_px)
    mask = morphology.remove_small_holes(mask, min_px)
    return mask


def integral(mask: np.ndarray) -> np.ndarray:
    return cv2.integral(mask.astype(np.uint8))


def box_fraction(ii: np.ndarray, x0, y0, x1, y1) -> np.ndarray:
    """Mean of the mask inside boxes (vectorised; coords in mask pixels)."""
    H, W = ii.shape[0] - 1, ii.shape[1] - 1
    x0 = np.clip(np.floor(x0).astype(int), 0, W); x1 = np.clip(np.ceil(x1).astype(int), 0, W)
    y0 = np.clip(np.floor(y0).astype(int), 0, H); y1 = np.clip(np.ceil(y1).astype(int), 0, H)
    s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    return s / area
