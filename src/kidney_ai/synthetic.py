"""Tiny synthetic 'kidney-like' slide set with a planted pattern, for smoke tests and CI.
Planted: in ~60% of patients a block of enlarged, dark, crowded nuclei. Also: pen marks, a blurred patch,
two fake scanners, a clinical table with eGFR, and a mixed-format layout (TIFF + PNG)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile


def _slide(rng, size=3072, affected=False, pen=False, blur=False, stain="HE", tint=0.0):
    img = np.full((size, size, 3), 245, np.uint8)
    yy, xx = np.mgrid[:size, :size]
    cx, cy = size / 2, size / 2
    tissue = ((xx - cx) / (size * 0.42)) ** 2 + ((yy - cy) / (size * 0.40)) ** 2 < 1
    base = np.array([228, 160, 190] if stain == "HE" else [225, 190, 215], np.float32)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 6) * 12
    tis = np.clip(base[None, None] + noise[..., None] + tint, 0, 255)
    img[tissue] = tis[tissue].astype(np.uint8)
    # tubules: lumen + ring of nuclei
    for _ in range(60):
        x, y = int(rng.uniform(0.2, 0.8) * size), int(rng.uniform(0.2, 0.8) * size)
        if not tissue[y, x]:
            continue
        r = int(rng.uniform(25, 45))
        cv2.circle(img, (x, y), r, (250, 245, 248), -1)
        for a in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            cv2.circle(img, (int(x + (r + 14) * np.cos(a)), int(y + (r + 14) * np.sin(a))), 12, (75, 55, 125), -1)
    # scattered nuclei
    for _ in range(5200):
        x, y = int(rng.uniform(0, size)), int(rng.uniform(0, size))
        if tissue[y, x]:
            cv2.circle(img, (x, y), int(rng.normal(13, 1.5)), (80, 60, 130), -1)
    if affected:                                   # the planted pattern
        x0, y0 = int(rng.uniform(0.3, 0.55) * size), int(rng.uniform(0.3, 0.55) * size)
        w = 900
        for _ in range(430):
            x, y = int(rng.uniform(x0, x0 + w)), int(rng.uniform(y0, y0 + w))
            if tissue[min(y, size - 1), min(x, size - 1)]:
                cv2.circle(img, (x, y), int(rng.normal(23, 2)), (40, 25, 95), -1)
    if pen:
        cv2.line(img, (200, 300), (size - 300, 420), (30, 160, 60), 14)
    if blur:
        sub = img[1800:2300, 400:900]
        img[1800:2300, 400:900] = cv2.GaussianBlur(sub, (0, 0), 12)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    return img


def make_dataset(out: str | Path, n_patients: int = 12, seed: int = 0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, clin = [], []
    for i in range(n_patients):
        affected = bool(i % 5 in (0, 1, 2))                 # ~60%
        pid = f"P{i:02d}"
        scanner = "ScannerA" if i % 2 == 0 else "ScannerB"
        tint = 0 if scanner == "ScannerA" else -6
        stains = ["HE"] + (["PAS"] if i < 3 else [])
        for st in stains:
            arr = _slide(rng, affected=affected and st == "HE", pen=(i % 4 == 1 and st == "HE"),
                         blur=(i % 6 == 2 and st == "HE"), stain=st, tint=tint)
            name = f"{pid}_{st}"
            if i % 7 == 6:                                   # one PNG to prove mixed formats work
                cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            else:
                tifffile.imwrite(out / f"{name}.tif", arr, photometric="rgb", tile=(256, 256),
                                 resolution=(1e4 / 0.25, 1e4 / 0.25), resolutionunit="CENTIMETER")
            rows.append(dict(slide_id=name, scanner=scanner, site="site1" if i < n_patients // 2 else "site2"))
        clin.append(dict(patient_id=pid.lower(), egfr=float(rng.normal(45 if affected else 80, 8)),
                         diagnosis="DKD" if affected else "Reference"))
    pd.DataFrame(rows).to_csv(out / "slide_manifest.csv", index=False)
    pd.DataFrame(clin).to_csv(out / "clinical.csv", index=False)
    return out
