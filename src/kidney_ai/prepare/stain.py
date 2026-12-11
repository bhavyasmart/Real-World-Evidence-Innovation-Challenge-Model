"""Macenko stain normalisation with per-slide source estimation and per-stain reference images."""
from __future__ import annotations

import numpy as np

_HE_DEFAULT = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
_MAXC_DEFAULT = np.array([1.9705, 1.0308])


def _od(img: np.ndarray, Io=240.0) -> np.ndarray:
    return -np.log((img.reshape(-1, 3).astype(np.float64) + 1.0) / Io)


def estimate(img: np.ndarray, Io=240.0, alpha=1.0, beta=0.15):
    """Returns (stain matrix 3x2, 99th-percentile concentrations 2)."""
    try:
        od = _od(img, Io)
        hat = od[~np.any(od < beta, axis=1)]
        if len(hat) < 100:
            return _HE_DEFAULT, _MAXC_DEFAULT
        _, vecs = np.linalg.eigh(np.cov(hat.T))
        v = vecs[:, 1:3]
        for i in range(2):
            if v[0, i] < 0:
                v[:, i] *= -1
        phi = np.arctan2(hat @ v[:, 1], hat @ v[:, 0])
        lo, hi = np.percentile(phi, [alpha, 100 - alpha])
        v1 = v @ np.array([np.cos(lo), np.sin(lo)])
        v2 = v @ np.array([np.cos(hi), np.sin(hi)])
        HE = np.stack([v1, v2], 1) if v1[0] > v2[0] else np.stack([v2, v1], 1)
        HE /= np.linalg.norm(HE, axis=0, keepdims=True)
        C = np.linalg.lstsq(HE, od.T, rcond=None)[0]
        return HE, np.percentile(C, 99, axis=1)
    except Exception:
        return _HE_DEFAULT, _MAXC_DEFAULT


class Macenko:
    """fit_target() once on a reference image; for each slide call source_params() on its thumbnail
    pixels; then transform() each tile with those slide-level parameters."""

    def __init__(self, Io=240.0):
        self.Io = Io
        self.HE_t, self.maxC_t = _HE_DEFAULT, _MAXC_DEFAULT

    def fit_target(self, ref: np.ndarray):
        self.HE_t, self.maxC_t = estimate(ref, self.Io)
        return self

    def source_params(self, img: np.ndarray):
        return estimate(img, self.Io)

    def transform(self, img: np.ndarray, src=None) -> np.ndarray:
        try:
            HE_s, maxC_s = src if src is not None else estimate(img, self.Io)
            od = _od(img, self.Io)
            C = np.linalg.lstsq(HE_s, od.T, rcond=None)[0]
            C = C * (self.maxC_t / np.maximum(maxC_s, 1e-6))[:, None]
            out = self.Io * np.exp(-(self.HE_t @ C))
            return np.clip(out.T.reshape(img.shape), 0, 255).astype(np.uint8)
        except Exception:
            return img


class StainBank:
    """Per-stain normalisers. stain_norm='none' returns tiles unchanged."""

    def __init__(self, mode: str = "macenko"):
        self.mode = mode
        self.norm: dict[str, Macenko] = {}

    def set_reference(self, stain: str, ref: np.ndarray):
        if self.mode == "macenko":
            self.norm[stain] = Macenko().fit_target(ref)

    def slide_params(self, stain: str, thumb_tissue: np.ndarray):
        if self.mode != "macenko":
            return None
        n = self.norm.setdefault(stain, Macenko())
        return n.source_params(thumb_tissue)

    def apply(self, stain: str, tile: np.ndarray, src=None) -> np.ndarray:
        if self.mode != "macenko":
            return tile
        return self.norm.setdefault(stain, Macenko()).transform(tile, src)
