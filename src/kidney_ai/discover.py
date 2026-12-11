"""Stage E2: score cells vs normal, describe areas, cluster areas across patients into candidate patterns."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .cells.measure import MEASURES
from .config import STRUCTURES, DiscoverCfg
from .normal import fallback_reference
from .utils import get_logger

log = get_logger()


def score_cells(cells: pd.DataFrame, ref: pd.DataFrame, cfg: DiscoverCfg, seed: int) -> pd.DataFrame:
    """Robust z-score per measure vs the matching (stain, structure) normal range; flag cells far out on >= 2 measures."""
    cells = cells.copy()
    Z = np.full((len(cells), len(MEASURES)), np.nan, np.float32)
    for (stain, sid), idx in cells.groupby(["stain", "structure_id"]).indices.items():
        r = fallback_reference(ref, stain, int(sid))
        for j, m in enumerate(MEASURES):
            if m in r.index:
                Z[idx, j] = (cells[m].to_numpy()[idx] - r.loc[m, "median"]) / r.loc[m, "sigma"]
    for j, m in enumerate(MEASURES):
        cells[f"z_{m}"] = Z[:, j]
    cells["n_far"] = (np.abs(Z) > cfg.z_thresh).sum(1)
    cells["cell_flag"] = cells.n_far >= cfg.min_z_measures
    X = np.nan_to_num(Z, nan=0.0)
    normal = cells.get("is_normal_sample", pd.Series(False, index=cells.index)).to_numpy(bool)
    fit = X[normal] if normal.sum() > 50 else X
    cells["if_score"] = -IsolationForest(n_estimators=200, random_state=seed).fit(fit).score_samples(X)
    return cells


def area_table(areas: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Add cell-level summaries to each unusual area."""
    zc = [f"z_{m}" for m in MEASURES]
    c = cells[cells.area_id.notna() & (cells.area_id != "")]
    g = c.groupby("area_id")
    s = g[zc].median().add_suffix("_med")
    s["n_cells"] = g.size()
    s["flag_frac"] = g.cell_flag.mean()
    out = areas.merge(s, left_on="area_id", right_index=True, how="left")
    out["has_cells"] = out.n_cells.fillna(0) > 0
    return out


class AreaEmbedder:
    """Fit on discovery areas, apply to anything (so held-out areas live in the same space)."""

    def __init__(self, cfg: DiscoverCfg, seed: int):
        self.cfg, self.seed = cfg, seed

    def _raw(self, areas, tile_feat):
        z = [c for c in areas.columns if c.endswith("_med") and c.startswith("z_")]
        struct = np.stack([(areas.structure == s).astype(float) for s in STRUCTURES.values() if s != "background"], 1)
        cellpart = areas[z + ["flag_frac"]].fillna(0).to_numpy(float)
        size = np.log1p(areas.n_tiles.to_numpy(float))[:, None]
        return tile_feat, np.hstack([cellpart, struct, size])

    def fit(self, areas, tile_feat):
        tf, rest = self._raw(areas, tile_feat)
        k = max(2, min(self.cfg.pca_dim, tf.shape[1], len(areas) - 1))
        self.pca = PCA(k, random_state=self.seed).fit(tf)
        self.sc = StandardScaler().fit(np.hstack([self.pca.transform(tf), rest]))
        return self

    def transform(self, areas, tile_feat):
        tf, rest = self._raw(areas, tile_feat)
        return self.sc.transform(np.hstack([self.pca.transform(tf), rest]))


def leiden_cluster(X: np.ndarray, k: int, resolution: float, seed: int) -> np.ndarray:
    import igraph as ig
    import leidenalg
    n = len(X)
    if n < 3:
        return np.zeros(n, int)
    k = min(k, n - 1)
    d, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    edges, w = set(), {}
    for i in range(n):
        for j, dist in zip(idx[i, 1:], d[i, 1:]):
            e = (min(i, j), max(i, j))
            edges.add(e)
            w[e] = max(w.get(e, 0.0), 1.0 / (1.0 + dist))
    g = ig.Graph(n=n, edges=list(edges))
    g.es["weight"] = [w[e] for e in edges]
    part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights="weight",
                                    resolution_parameter=resolution, seed=seed)
    return np.array(part.membership)


def jaccard_best(a_labels: np.ndarray, b_labels: np.ndarray) -> dict:
    """For each cluster in a, the best Jaccard overlap with any cluster in b."""
    out = {}
    for ca in np.unique(a_labels):
        A = a_labels == ca
        out[ca] = max((np.sum(A & (b_labels == cb)) / max(np.sum(A | (b_labels == cb)), 1)
                       for cb in np.unique(b_labels)), default=0.0)
    return out


def discover_patterns(areas: pd.DataFrame, tile_feats: dict[str, np.ndarray], cfg: DiscoverCfg, seed: int):
    """areas: all areas (discovery + holdout). tile_feats: {backbone: [n_areas, D] mean tile features}.
    Returns (areas with pattern ids, patterns table, embedders, embeddings of discovery areas per backbone)."""
    names = list(tile_feats)
    disc = (areas.split == "discovery").to_numpy()
    if disc.sum() < 3:
        disc = np.ones(len(areas), bool)
    emb, X = {}, {}
    for nme in names:
        e = AreaEmbedder(cfg, seed).fit(areas[disc], tile_feats[nme][disc])
        emb[nme], X[nme] = e, e.transform(areas, tile_feats[nme])
    lab = {nme: np.full(len(areas), -1) for nme in names}
    for nme in names:
        lab[nme][disc] = leiden_cluster(X[nme][disc], cfg.knn, cfg.leiden_resolution, seed)
    primary = names[0]
    a = areas.copy()
    a["pattern"] = lab[primary]
    # two-model agreement on discovery areas
    agree = {c: 1.0 for c in np.unique(lab[primary][disc])}
    if len(names) > 1:
        agree = {c: min(jaccard_best(lab[primary][disc], lab[n][disc]).get(c, 0.0) for n in names[1:])
                 for c in np.unique(lab[primary][disc])}
    rows = []
    for c in np.unique(lab[primary][disc]):
        m = (a.pattern == c).to_numpy() & disc
        sub = a[m]
        share = sub.patient_id.value_counts(normalize=True).iloc[0]
        rows.append(dict(
            pattern=int(c), n_areas=int(m.sum()), n_patients=int(sub.patient_id.nunique()),
            top_patient_share=float(share), structure=sub.structure.mode().iloc[0], stain=sub.stain.mode().iloc[0],
            median_flag_frac=float(sub.flag_frac.median()) if "flag_frac" in sub else np.nan,
            mean_tile_score=float(sub.mean_score.mean()), model_agreement=float(agree[c]),
            two_model_ok=bool(agree[c] >= cfg.agree_jaccard)))
    pats = pd.DataFrame(rows)
    return a, pats, emb, X, lab
