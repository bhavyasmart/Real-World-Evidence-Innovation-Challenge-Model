"""Stage E1: what do normal cells look like? Robust median/MAD ranges per (stain, structure)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cells.measure import MEASURES
from .config import STRUCTURES


def sample_normal_tiles(tiles: pd.DataFrame, score_col: str, n_patients: int, per_patient: int, seed: int) -> pd.DataFrame:
    """Normal-looking tiles: discovery patients only, unflagged, below the median score of their group.
    Healthy reference slides (if present) are always included first."""
    t = tiles[(tiles.split == "discovery") & tiles.qc_pass & ~tiles[score_col.replace("score", "flag")] & tiles[score_col].notna()]
    t = t[t[score_col] <= t.groupby("group")[score_col].transform("median")]
    rng = np.random.default_rng(seed)
    pats = list(t.patient_id.unique())
    ref = set(t.loc[t.get("is_reference", False) == True, "patient_id"])  # noqa: E712
    order = sorted(ref) + [p for p in rng.permutation([p for p in pats if p not in ref])]
    out = [t[t.patient_id == p].sample(min(per_patient, (t.patient_id == p).sum()), random_state=seed)
           for p in order[:n_patients]]
    return pd.concat(out) if out else t.iloc[:0]


def build_reference(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per (stain, structure_id, measure): median, MAD-based sigma, 5-95 percentile range, n."""
    rows = []
    for (stain, sid), g in cells.groupby(["stain", "structure_id"]):
        if len(g) < 30:
            continue
        for m in MEASURES:
            v = g[m].dropna().to_numpy()
            if len(v) < 30:
                continue
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med)))
            rows.append(dict(stain=stain, structure_id=int(sid), structure=STRUCTURES.get(int(sid), "?"),
                             measure=m, median=med, sigma=max(1.4826 * mad, 1e-6),
                             p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)), n=len(v)))
    return pd.DataFrame(rows)


def fallback_reference(ref: pd.DataFrame, stain: str, sid: int) -> pd.DataFrame:
    """Use (stain, structure); else the same stain across structures; else everything."""
    r = ref[(ref.stain == stain) & (ref.structure_id == sid)]
    if r.empty:
        r = ref[ref.stain == stain].groupby("measure", as_index=False)[["median", "sigma", "p05", "p95"]].mean()
    if r.empty:
        r = ref.groupby("measure", as_index=False)[["median", "sigma", "p05", "p95"]].mean()
    return r.set_index("measure")
