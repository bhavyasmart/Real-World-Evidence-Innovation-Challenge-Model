"""Tile-level quality control: blur, pen marks, folds/dark, glass. HistoQC can be run in addition
(see scripts/run_histoqc.sh); these rules keep the one-command pipeline self-contained."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import PrepareCfg


def tile_metrics(tile: np.ndarray) -> dict:
    gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(tile, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    tissue = float(np.mean((gray < 220) & (s > 20)))
    green = (h >= 35) & (h <= 90) & (s > 70) & (v > 40)
    blue_ink = (h >= 95) & (h <= 112) & (s > 170) & (v > 90)
    black = (v < 45) & (s < 60)
    pen = float(np.mean(green | blue_ink | black))
    # folds are dark pink/red or grey; dense hematoxylin-blue nuclei (hue ~110-150) are NOT folds
    fold = (gray < 90) & ((h < 20) | (h > 155) | (s < 50))
    dark = float(np.mean(fold))
    return {"tissue_px": tissue, "blur": blur, "pen_frac": pen, "dark_frac": dark,
            "sat_mean": float(s.mean())}


def qc_decision(m: dict, cfg: PrepareCfg, blur_median: float | None = None) -> tuple[bool, str]:
    """blur is flagged only if it is low in absolute terms AND low relative to the slide's own median
    (smooth stroma on a sharp slide is not 'blur')."""
    reasons = []
    if m["tissue_px"] < cfg.min_tissue_frac * 0.6:
        reasons.append("glass")
    if m["blur"] < cfg.blur_min and (blur_median is None or m["blur"] < 0.25 * blur_median):
        reasons.append("blur")
    if m["pen_frac"] > cfg.pen_max:
        reasons.append("pen")
    if m["dark_frac"] > cfg.dark_max:
        reasons.append("fold")
    return (not reasons), ",".join(reasons)
