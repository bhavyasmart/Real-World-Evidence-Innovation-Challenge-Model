"""Stage D1: embed every clean tile with each backbone. One .npz per slide per backbone (restartable)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..config import Config
from ..io.readers import open_slide
from ..prepare.stain import StainBank
from ..utils import get_logger, save_npz

log = get_logger()


def build_stain_bank(manifest: pd.DataFrame, cfg: Config, out_dir: Path) -> StainBank:
    """One reference tile per stain: user supplied, else the slide closest to median saturation."""
    bank = StainBank(cfg.prepare.stain_norm)
    if cfg.prepare.stain_norm != "macenko":
        return bank
    ref_dir = out_dir / "stain_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for stain, grp in manifest[manifest.ok].groupby("stain"):
        p = ref_dir / f"{stain.replace('/', '_')}.png"
        if cfg.prepare.stain_reference and stain in ("H&E", "unknown"):
            img = cv2.cvtColor(cv2.imread(cfg.prepare.stain_reference), cv2.COLOR_BGR2RGB)
        elif p.exists():
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        else:
            row = grp.iloc[len(grp) // 2]
            with open_slide(row["path"], cfg.data.assumed_mpp) as r:
                th, _ = r.thumbnail(1024)
            img = th
            cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        bank.set_reference(stain, img)
    return bank


def _slide_stain_params(reader, stain, bank, thumb_max=1024):
    th, _ = reader.thumbnail(thumb_max)
    px = th[th.mean(-1) < 220]
    if len(px) < 500:
        return None
    return bank.slide_params(stain, px.reshape(-1, 1, 3))


def extract_slide(row: pd.Series, tiles: pd.DataFrame, backbone, bank: StainBank, cfg: Config,
                  out_dir: Path, force: bool = False) -> dict:
    path = out_dir / "features" / backbone.name / f"{row['slide_id']}.npz"
    if path.exists() and not force:
        return {"slide_id": row["slide_id"], "cached": True}
    clean = tiles[tiles.qc_pass]
    if clean.empty:
        save_npz(path, feat=np.zeros((0, backbone.dim), np.float16), tile_id=np.zeros(0, np.int64))
        return {"slide_id": row["slide_id"], "n": 0}
    stain = row["stain"]
    with open_slide(row["path"], cfg.data.assumed_mpp) as r:
        src = _slide_stain_params(r, stain, bank) if cfg.prepare.stain_norm == "macenko" else None
        bs = cfg.features.batch_size

        def load(i0):
            sub = clean.iloc[i0:i0 + bs]
            return np.stack([bank.apply(stain, r.read_tile(int(x), int(y), cfg.prepare.tile_size,
                                                           cfg.prepare.target_mpp), src)
                             for x, y in zip(sub.x, sub.y)])
        feats = []
        with ThreadPoolExecutor(max(1, min(4, cfg.runtime.workers))) as ex:
            futs = [ex.submit(load, i) for i in range(0, len(clean), bs)]
            for f in futs:
                feats.append(backbone.embed(f.result()))
    save_npz(path, feat=np.concatenate(feats).astype(np.float16), tile_id=clean.tile_id.to_numpy())
    return {"slide_id": row["slide_id"], "n": len(clean)}
