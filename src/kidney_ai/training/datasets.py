"""Datasets and augmentations for the training pipeline. Training only ever sees DISCOVERY patients."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..config import STRUCTURE_IDS
from ..io.readers import open_slide
from ..utils import read_json


def augment(img: np.ndarray, rng: np.random.Generator, stain_strength: float = 0.2) -> np.ndarray:
    """Flips/rot90 + optical-density channel jitter (stain/scanner simulation) + brightness/contrast."""
    if rng.random() < 0.5:
        img = img[:, ::-1]
    if rng.random() < 0.5:
        img = img[::-1]
    img = np.rot90(img, int(rng.integers(4)))
    od = -np.log((img.astype(np.float32) + 1.0) / 256.0)
    od = od * rng.normal(1.0, stain_strength, 3).astype(np.float32) + rng.normal(0, 0.03, 3).astype(np.float32)
    out = 256.0 * np.exp(-od) - 1.0
    out = (out - 128) * rng.uniform(0.85, 1.15) + 128 + rng.uniform(-12, 12)
    return np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8))


class ReaderCache(threading.local):
    """Per-thread cache of open slides (OpenSlide handles are cheap to keep, expensive to reopen)."""
    def __init__(self):
        self.d: dict = {}

    def get(self, path, mpp):
        if path not in self.d:
            if len(self.d) > 24:
                self.d.pop(next(iter(self.d))).close()
            self.d[path] = open_slide(path, mpp)
        return self.d[path]


def discovery_tiles(run_dir: str | Path, max_per_slide: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Clean tiles from discovery patients only, joined with slide path/stain."""
    run_dir = Path(run_dir)
    man = pd.read_parquet(run_dir / "inventory.parquet")
    man = man[man.ok & (man.split == "discovery")].set_index("slide_id")
    parts = []
    for sid in man.index:
        p = run_dir / "tiles" / f"{sid}.parquet"
        if p.exists():
            t = pd.read_parquet(p)
            t = t[t.qc_pass]
            if max_per_slide and len(t) > max_per_slide:
                t = t.sample(max_per_slide, random_state=seed)
            t = t.assign(path=man.loc[sid, "path"], stain=man.loc[sid, "stain"], patient_id=man.loc[sid, "patient_id"])
            parts.append(t)
    if not parts:
        raise RuntimeError("no discovery tiles found; run the pipeline through the 'prepare' stage first")
    return pd.concat(parts, ignore_index=True)


def holdout_ids(run_dir: str | Path) -> set[str]:
    p = Path(run_dir) / "split.json"
    return {k.lower() for k, v in read_json(p).items() if v == "holdout"} if p.exists() else set()


# ---------------------------------------------------------------- segmentation pairs
def _geojson_to_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """QuPath GeoJSON (Polygon/MultiPolygon with properties.classification.name) -> class-id mask."""
    mask = np.zeros(shape, np.uint8)
    gj = json.loads(path.read_text())
    feats = gj["features"] if isinstance(gj, dict) and "features" in gj else gj
    for f in feats:
        name = (f.get("properties", {}).get("classification", {}) or {}).get("name", "").lower()
        cid = STRUCTURE_IDS.get(name) or STRUCTURE_IDS.get({"glomeruli": "glomerulus", "tubules": "tubule",
                                                              "vessels": "vessel", "interstitial": "interstitium"}.get(name, ""), 0)
        geom = f["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            cv2.fillPoly(mask, [np.round(np.array(poly[0])).astype(np.int32)], int(cid))
    return mask


def load_pairs(folder: str | Path, exclude_patients: set[str] | None = None) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Image/mask pairs: X.png + X_mask.png (pixel value = class id) or X.png + X.geojson."""
    folder, out = Path(folder), []
    for img_p in sorted(list(folder.glob("*.png")) + list(folder.glob("*.jpg"))):
        if img_p.stem.endswith("_mask"):
            continue
        key = img_p.stem.split("_")[0].lower()
        if exclude_patients and key in exclude_patients:
            continue
        img = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        mp, gp = folder / f"{img_p.stem}_mask.png", folder / f"{img_p.stem}.geojson"
        if mp.exists():
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        elif gp.exists():
            mask = _geojson_to_mask(gp, img.shape[:2])
        else:
            continue
        out.append((img, mask, key))
    if not out:
        raise RuntimeError(f"no image/mask pairs found in {folder}")
    return out
