"""Per-nucleus measurements: size, shape, colour, texture, crowding."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from skimage import color, measure
from skimage.feature import graycomatrix, graycoprops

MEASURES = ["area_um2", "roundness", "eccentricity", "solidity", "darkness", "h_od",
            "tex_contrast", "tex_homogeneity", "neighbours", "nn_dist_um"]


def measure_tile(labels: np.ndarray, rgb: np.ndarray, mpp: float, x0: int, y0: int, mpp_l0: float,
                 core: tuple[int, int, int, int] | None = None, texture: bool = True) -> pd.DataFrame:
    """x0, y0: level-0 position of the tile. `core` = (xmin, ymin, xmax, ymax) in tile px; nuclei whose centroid
    falls outside it are dropped so overlapping tiles do not count a nucleus twice."""
    gray = (color.rgb2gray(rgb) * 255).astype(np.uint8)
    hed = color.rgb2hed(rgb)[..., 0]
    rows = []
    for r in measure.regionprops(labels):
        cy, cx = r.centroid
        if core and not (core[0] <= cx < core[2] and core[1] <= cy < core[3]):
            continue
        per = max(r.perimeter, 1.0)
        m = labels[r.slice] == r.label
        g = gray[r.slice]
        row = dict(
            x=x0 + cx * mpp / mpp_l0, y=y0 + cy * mpp / mpp_l0,
            area_um2=r.area * mpp ** 2, roundness=float(min(1.0, 4 * np.pi * r.area / per ** 2)),
            eccentricity=float(r.eccentricity), solidity=float(r.solidity),
            darkness=float(1 - g[m].mean() / 255.0), h_od=float(hed[r.slice][m].mean()))
        if texture and r.area >= 20:
            q = (np.where(m, g, 0) // 16).astype(np.uint8)
            gl = graycomatrix(q, [1], [0, np.pi / 2], levels=16, symmetric=True, normed=True)
            row["tex_contrast"] = float(graycoprops(gl, "contrast").mean())
            row["tex_homogeneity"] = float(graycoprops(gl, "homogeneity").mean())
        else:
            row["tex_contrast"] = row["tex_homogeneity"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def add_crowding(cells: pd.DataFrame, mpp_l0: float, radius_um: float) -> pd.DataFrame:
    """Neighbour count within radius and nearest-neighbour distance (per slide, level-0 coordinates)."""
    cells = cells.copy()
    cells["neighbours"], cells["nn_dist_um"] = np.nan, np.nan
    for sid, idx in cells.groupby("slide_id").groups.items():
        xy = cells.loc[idx, ["x", "y"]].to_numpy() * mpp_l0
        if len(xy) < 2:
            continue
        tree = cKDTree(xy)
        cells.loc[idx, "neighbours"] = [len(v) - 1 for v in tree.query_ball_point(xy, radius_um)]
        cells.loc[idx, "nn_dist_um"] = tree.query(xy, k=2)[0][:, 1]
    return cells
