"""Stage D3: cell-level work, only inside unusual areas and a normal-looking sample."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..io.readers import SlideReader
from ..prepare.stain import StainBank
from .measure import add_crowding, measure_tile


def cell_tile_boxes(boxes_l0: list[tuple[int, int, int, int]], mpp_l0: float, cfg: Config) -> list[tuple[int, int]]:
    """512-px cell tiles (overlap 64) covering the union of the given level-0 boxes; only tiles touching a box."""
    size_l0 = cfg.cells.tile_size * cfg.prepare.target_mpp / mpp_l0
    step = (cfg.cells.tile_size - cfg.cells.overlap) * cfg.prepare.target_mpp / mpp_l0
    seen, out = set(), []
    for x0, y0, x1, y1 in boxes_l0:
        for gx in range(int(x0 // step), int(np.ceil(x1 / step))):
            for gy in range(int(y0 // step), int(np.ceil(y1 / step))):
                if (gx, gy) not in seen:
                    seen.add((gx, gy))
                    out.append((int(gx * step), int(gy * step)))
    return out


def measure_slide_region(reader: SlideReader, slide_id: str, stain: str, tile_xy: list[tuple[int, int]], seg,
                         bank: StainBank, src, struct_map, cfg: Config, mpp_l0: float, tag: dict) -> pd.DataFrame:
    ov = cfg.cells.overlap
    core = (ov // 2, ov // 2, cfg.cells.tile_size - ov // 2, cfg.cells.tile_size - ov // 2)
    parts = []
    for x, y in tile_xy:
        rgb = reader.read_tile(x, y, cfg.cells.tile_size, cfg.prepare.target_mpp)
        rgb = bank.apply(stain, rgb, src)
        lab = seg.segment(rgb, cfg.prepare.target_mpp)
        df = measure_tile(lab, rgb, cfg.prepare.target_mpp, x, y, mpp_l0, core, cfg.cells.texture)
        if len(df):
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    cells = pd.concat(parts, ignore_index=True)
    cells.insert(0, "slide_id", slide_id)
    cells["stain"] = stain
    cells["structure_id"] = struct_map.lookup(cells.x, cells.y) if struct_map is not None else 4
    cells = add_crowding(cells, mpp_l0, cfg.cells.neighbour_radius_um)
    for k, v in tag.items():
        cells[k] = v
    return cells
