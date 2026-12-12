"""Stage D2: tile-level discovery. Like-with-like k-NN look-alike score (always from OTHER patients),
Isolation Forest cross-check, per-group cut-offs, DBSCAN grouping of flagged tiles into unusual areas."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest

from ..config import ScanCfg
from ..utils import get_logger, stable_hash01

log = get_logger()


def l2norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


class _Index:
    def __init__(self, X: np.ndarray):
        self.X = X
        self.faiss = None
        try:
            import faiss
            d = X.shape[1]
            if len(X) > 300_000:
                nlist = int(4 * np.sqrt(len(X)))
                q = faiss.IndexFlatIP(d)
                idx = faiss.IndexIVFFlat(q, d, nlist, faiss.METRIC_INNER_PRODUCT)
                rng = np.random.default_rng(0)
                idx.train(X[rng.choice(len(X), min(len(X), 200_000), replace=False)])
                idx.nprobe = 16
            else:
                idx = faiss.IndexFlatIP(d)
            idx.add(X)
            self.faiss = idx
        except ImportError:
            from sklearn.neighbors import NearestNeighbors
            self.nn = NearestNeighbors(metric="cosine").fit(X)

    def mean_dist(self, Q: np.ndarray, k: int) -> np.ndarray:
        k = min(k, len(self.X))
        if self.faiss is not None:
            sim, _ = self.faiss.search(Q, k)
            sim = np.where(np.isfinite(sim), sim, np.nan)
            return (1.0 - sim).mean(1)
        d, _ = self.nn.kneighbors(Q, n_neighbors=k)
        return d.mean(1)


def patient_folds(patients: np.ndarray, pool: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold id per tile (pool patients only; -1 for others). With <= n_folds patients it is leave-one-patient-out."""
    pool_pat = sorted(set(patients[pool]), key=lambda p: stable_hash01(p, seed))
    nf = min(n_folds, len(pool_pat))
    fold_of = {p: i % nf for i, p in enumerate(pool_pat)}
    return np.array([fold_of.get(p, -1) if m else -1 for p, m in zip(patients, pool)])


def knn_scores(F: np.ndarray, patients: np.ndarray, pool: np.ndarray, k: int, n_folds: int, seed: int) -> np.ndarray:
    """Mean cosine distance to the k nearest look-alike tiles from other patients in the pool.
    pool = tiles allowed to act as look-alikes (discovery patients). Held-out tiles are queried against the full pool."""
    scores = np.full(len(F), np.nan, np.float32)
    fold = patient_folds(patients, pool, n_folds, seed)
    folds = sorted(set(fold[fold >= 0]))
    for f in folds:
        ref = pool & (fold != f)
        q = fold == f
        if ref.sum() < 5 or q.sum() == 0:
            continue
        scores[q] = _Index(F[ref]).mean_dist(F[q], k)
    outside = ~pool
    if outside.any() and pool.sum() >= 5:
        scores[outside] = _Index(F[pool]).mean_dist(F[outside], k)
    return scores


def iforest_scores(F: np.ndarray, pool: np.ndarray, max_fit: int, seed: int) -> np.ndarray:
    idx = np.where(pool)[0]
    if len(idx) < 20:
        return np.full(len(F), np.nan, np.float32)
    rng = np.random.default_rng(seed)
    fit = rng.choice(idx, min(len(idx), max_fit), replace=False)
    m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(F[fit])
    return (-m.score_samples(F)).astype(np.float32)           # higher = more unusual


def score_tiles(tiles: pd.DataFrame, feats: np.ndarray, cfg: ScanCfg, seed: int, tag: str) -> pd.DataFrame:
    """tiles: columns patient_id, stain, structure, split, is_reference (aligned with feats rows).
    Adds score_{tag}, if_{tag}, cut_{tag}, flag_{tag}."""
    n = len(tiles)
    score = np.full(n, np.nan, np.float32)
    iso = np.full(n, np.nan, np.float32)
    cut = np.full(n, np.nan, np.float32)
    F = l2norm(feats)
    patients = tiles.patient_id.to_numpy()
    is_pool = (tiles.split == "discovery").to_numpy()
    if not is_pool.any():                       # no split available (e.g. tiny runs): everything is discovery
        is_pool = np.ones(n, bool)
    is_ref = tiles.is_reference.to_numpy() if "is_reference" in tiles else np.zeros(n, bool)
    group_key = tiles.stain.astype(str) + "|" + tiles.structure.astype(str)
    sizes = group_key[is_pool].value_counts()
    # small groups fall back to stain-only so every tile still gets a like-with-like comparison
    group_key = np.where(group_key.map(sizes).fillna(0).to_numpy() >= cfg.min_group_size,
                         group_key, tiles.stain.astype(str) + "|ALL")
    for g in sorted(set(group_key)):
        m = group_key == g
        pool = m & is_pool
        if pool.sum() < max(20, cfg.k + 1):
            log.warning("group %s too small for scoring (%d pool tiles)", g, pool.sum())
            continue
        idx = np.where(m)[0]
        s = knn_scores(F[idx], patients[idx], pool[idx], cfg.k, cfg.n_folds, seed)
        score[idx] = s
        iso[idx] = iforest_scores(F[idx], pool[idx], cfg.iforest_max_fit, seed)
        calib = (is_ref[idx] & pool[idx]) if (cfg.use_reference_for_cutoff and (is_ref[idx] & pool[idx]).sum() >= 50) \
            else pool[idx]
        calib = calib & np.isfinite(s)
        cut[idx] = np.quantile(s[calib], cfg.flag_quantile) if calib.sum() else np.nan
    out = tiles.copy()
    out[f"score_{tag}"], out[f"if_{tag}"], out[f"cut_{tag}"] = score, iso, cut
    out[f"flag_{tag}"] = (score > cut) & np.isfinite(score)
    out["group"] = group_key
    return out


def find_areas(tiles: pd.DataFrame, flag_col: str, score_col: str, cfg: ScanCfg) -> tuple[pd.DataFrame, pd.Series]:
    """DBSCAN over flagged tile centres per slide. Returns (areas table, area_id per tile row)."""
    area_of = pd.Series("", index=tiles.index, dtype=object)
    rows = []
    for sid, t in tiles[tiles[flag_col]].groupby("slide_id"):
        f0 = float(t.footprint.iloc[0])
        xy = np.c_[t.x + f0 / 2, t.y + f0 / 2]
        lab = DBSCAN(eps=cfg.eps_factor * f0, min_samples=cfg.min_area_tiles).fit_predict(xy)
        for L in sorted(set(lab) - {-1}):
            sel = t[lab == L]
            aid = f"{sid}__a{L}"
            area_of.loc[sel.index] = aid
            rows.append(dict(
                area_id=aid, slide_id=sid, patient_id=sel.patient_id.iloc[0], split=sel.split.iloc[0],
                stain=sel.stain.iloc[0], structure=sel.structure.mode().iloc[0], n_tiles=len(sel),
                x0=int(sel.x.min()), y0=int(sel.y.min()), x1=int((sel.x + f0).max()), y1=int((sel.y + f0).max()),
                mean_score=float(sel[score_col].mean()), footprint=int(f0), mpp=float(sel.mpp.iloc[0]),
                tissue_mm2=float(sel.tissue_mm2.iloc[0]), scanner=sel.scanner.iloc[0] if "scanner" in sel else "unknown"))
    return pd.DataFrame(rows), area_of
