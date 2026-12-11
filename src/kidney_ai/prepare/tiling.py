"""Stage C: tissue finding, tile grid, per-tile QC -> one restartable Parquet table per slide."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..io.readers import SlideReader
from ..utils import get_logger, write_parquet
from .qc import qc_decision, tile_metrics
from .tissue import box_fraction, integral, tissue_mask

log = get_logger()


def slide_tissue(reader: SlideReader, cfg: Config, mpp: float):
    thumb, ds = reader.thumbnail(cfg.prepare.thumb_max)
    mask = tissue_mask(thumb, mpp * ds, cfg.prepare.min_object_mm2)
    return thumb, mask, ds


def tile_grid(reader: SlideReader, mask: np.ndarray, ds: float, mpp: float, cfg: Config) -> pd.DataFrame:
    f0 = int(round(cfg.prepare.tile_size * cfg.prepare.target_mpp / mpp))   # tile footprint, level-0 px
    xs = np.arange(0, reader.width - f0 + 1, f0)
    ys = np.arange(0, reader.height - f0 + 1, f0)
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    frac = box_fraction(integral(mask), gx / ds, gy / ds, (gx + f0) / ds, (gy + f0) / ds)
    keep = frac >= cfg.prepare.min_tissue_frac
    df = pd.DataFrame({"x": gx[keep], "y": gy[keep], "footprint": f0, "mask_frac": frac[keep]})
    if cfg.prepare.max_tiles_per_slide and len(df) > cfg.prepare.max_tiles_per_slide:
        df = df.sample(cfg.prepare.max_tiles_per_slide, random_state=cfg.runtime.seed).sort_values(["y", "x"])
    return df.reset_index(drop=True)


def prepare_slide(row: pd.Series, cfg: Config, out_dir: Path, force: bool = False) -> dict:
    """Returns a small summary dict. Skips work when the tile table already exists."""
    from ..io.readers import open_slide
    sid = row["slide_id"]
    path = out_dir / "tiles" / f"{sid}.parquet"
    if path.exists() and not force:
        n = len(pd.read_parquet(path, columns=["tile_id"]))
        return {"slide_id": sid, "n_tiles": n, "cached": True}
    mpp = float(row.get("mpp") or cfg.data.assumed_mpp)
    with open_slide(row["path"], cfg.data.assumed_mpp) as r:
        thumb, mask, ds = slide_tissue(r, cfg, mpp)
        grid = tile_grid(r, mask, ds, mpp, cfg)
        rows = []
        for x, y in zip(grid.x, grid.y):
            m = tile_metrics(r.read_tile(int(x), int(y), cfg.prepare.tile_size, cfg.prepare.target_mpp))
            rows.append(m)
        qc = pd.DataFrame(rows)
        med = float(qc.blur.median()) if len(qc) else None
        dec = [qc_decision(r, cfg.prepare, med) for r in rows]
        qc["qc_pass"], qc["qc_reason"] = [d[0] for d in dec], [d[1] for d in dec]
        tiles = pd.concat([grid, qc], axis=1)
        tiles.insert(0, "tile_id", np.arange(len(tiles)))
        tiles.insert(0, "slide_id", sid)
        tiles["mpp"] = mpp
        tiles["tissue_mm2"] = float(mask.sum() * (mpp * ds) ** 2 / 1e6)
        write_parquet(tiles, path)
        # keep a small tissue-mask preview for review
        import cv2
        prev = out_dir / "qc_previews"
        prev.mkdir(exist_ok=True, parents=True)
        over = thumb.copy()
        over[~mask] = (0.6 * over[~mask] + 0.4 * 255).astype(np.uint8)
        cv2.imwrite(str(prev / f"{sid}.jpg"), cv2.cvtColor(over, cv2.COLOR_RGB2BGR))
    return {"slide_id": sid, "n_tiles": len(tiles), "n_clean": int(tiles.qc_pass.sum()), "cached": False}
