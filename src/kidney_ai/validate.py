"""Stage F/G: every candidate pattern must survive the noise checks before it can be called a finding."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors

from .config import ValidateCfg
from .discover import leiden_cluster
from .utils import get_logger

log = get_logger()


def assign_holdout(areas: pd.DataFrame, X: np.ndarray) -> pd.Series:
    """Map held-out areas to the nearest discovery pattern (or -1 if they sit outside every pattern)."""
    disc = (areas.split == "discovery").to_numpy() & (areas.pattern >= 0).to_numpy()
    out = areas.pattern.copy()
    ho = (areas.split == "holdout").to_numpy()
    if disc.sum() < 5 or not ho.any():
        return out
    nn = NearestNeighbors(n_neighbors=2).fit(X[disc])
    d_disc = nn.kneighbors(X[disc])[0][:, 1]
    lim = np.percentile(d_disc, 95)
    d, i = nn.kneighbors(X[ho], n_neighbors=1)
    pred = areas.pattern.to_numpy()[disc][i[:, 0]]
    out.loc[ho] = np.where(d[:, 0] <= lim, pred, -1)
    return out


def batch_auc(areas: pd.DataFrame, member: np.ndarray, cols=("scanner", "stain", "site")) -> float:
    """Can scanner/stain/site alone predict pattern membership? AUC near 0.5 means no."""
    cols = [c for c in cols if c in areas and areas[c].nunique() > 1]
    if not cols or member.sum() < 3 or (~member).sum() < 3:
        return float("nan")
    X = pd.get_dummies(areas[cols].astype(str)).to_numpy(float)
    groups = areas.patient_id.to_numpy()
    n_splits = min(5, len(set(groups)))
    if n_splits < 2:
        return float("nan")
    scores = np.zeros(len(areas))
    for tr, te in GroupKFold(n_splits).split(X, member, groups):
        if len(set(member[tr])) < 2:
            scores[te] = member[tr].mean()
            continue
        scores[te] = LogisticRegression(max_iter=500).fit(X[tr], member[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(member, scores)) if len(set(member)) > 1 else float("nan")


def damage_fraction(areas: pd.DataFrame, tiles_all: pd.DataFrame) -> pd.Series:
    """Share of tiles around each area (its box grown by one tile) that failed QC (fold/pen/blur)."""
    out = {}
    for sid, a in areas.groupby("slide_id"):
        t = tiles_all[tiles_all.slide_id == sid]
        cx, cy = (t.x + t.footprint / 2).to_numpy(), (t.y + t.footprint / 2).to_numpy()
        bad = (~t.qc_pass).to_numpy() & t.qc_reason.str.contains("fold|pen|blur", regex=True).to_numpy()
        for _, r in a.iterrows():
            f = r.footprint
            m = (cx >= r.x0 - f) & (cx <= r.x1 + f) & (cy >= r.y0 - f) & (cy <= r.y1 + f)
            out[r.area_id] = float(bad[m].mean()) if m.any() else 0.0
    return areas.area_id.map(out).fillna(0.0)


def stability(X: np.ndarray, groups: np.ndarray, labels: np.ndarray, cfg: ValidateCfg, knn: int, res: float, seed: int):
    """Re-cluster on random 80% of patients; a pattern 'survives' if some new cluster overlaps it (Jaccard)."""
    rng = np.random.default_rng(seed)
    pats = sorted(set(groups))
    hits = {c: 0 for c in np.unique(labels)}
    for r in range(cfg.stability_runs):
        keep_p = set(rng.choice(pats, max(2, int(0.8 * len(pats))), replace=False))
        m = np.array([g in keep_p for g in groups])
        new = leiden_cluster(X[m], knn, res, seed + r + 1)
        for c in hits:
            A = labels[m] == c
            if A.sum() == 0:
                continue
            best = max((np.sum(A & (new == k)) / np.sum(A | (new == k)) for k in np.unique(new)), default=0)
            hits[c] += int(best >= cfg.stability_jaccard)
    return hits


def known_or_new(centroid: np.ndarray, protos: dict[str, np.ndarray] | None, thr: float = 0.85):
    if not protos:
        return "unlabelled", "", np.nan
    c = centroid / max(np.linalg.norm(centroid), 1e-8)
    sims = {k: float(c @ (v / max(np.linalg.norm(v), 1e-8))) for k, v in protos.items()}
    k = max(sims, key=sims.get)
    return ("known" if sims[k] >= thr else "possibly new"), k, sims[k]


def validate_patterns(areas: pd.DataFrame, pats: pd.DataFrame, X: np.ndarray, raw_feat: np.ndarray, tiles_all: pd.DataFrame,
                      manifest: pd.DataFrame, cfg: ValidateCfg, dcfg, seed: int, protos=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (areas with assigned patterns + damage, pattern validation table)."""
    a = areas.copy()
    a["pattern_assigned"] = assign_holdout(a, X)
    a["damage_frac"] = damage_fraction(a, tiles_all)
    disc = (a.split == "discovery").to_numpy()
    groups = a.patient_id.to_numpy()
    hits = stability(X[disc], groups[disc], a.pattern.to_numpy()[disc], cfg, dcfg.knn, dcfg.leiden_resolution, seed) \
        if disc.sum() > 6 else {}
    pat_split = manifest.drop_duplicates("patient_id").set_index("patient_id").split
    n_dis, n_ho = int((pat_split == "discovery").sum()), int((pat_split == "holdout").sum())
    egfr_cols = [c for c in manifest.columns if c.startswith("clin_") and "egfr" in c]
    tissue = a.drop_duplicates("slide_id").groupby("patient_id").tissue_mm2.sum()
    rows = []
    for _, p in pats.iterrows():
        c = int(p.pattern)
        m_disc = (a.pattern == c).to_numpy() & disc
        r = dict(pattern=c)
        r["batch_auc"] = batch_auc(a[disc], m_disc[disc])
        r["damage_median"] = float(a.damage_frac[m_disc].median())
        r["stability_hits"] = int(hits.get(c, 0))
        d_pat = set(a.patient_id[m_disc])
        h_pat = set(a.patient_id[((a.pattern_assigned == c) & ~disc).to_numpy()])
        r["holdout_patients_with"], r["holdout_patients"] = len(h_pat), n_ho
        if n_ho >= cfg.min_holdout_patients:
            _, pval = fisher_exact([[len(h_pat), n_ho - len(h_pat)], [len(d_pat), max(n_dis - len(d_pat), 0)]],
                                   alternative="less")
            r["holdout_p"] = float(pval)
            r["holdout_ok"] = bool(pval >= cfg.holdout_alpha)
        else:
            r["holdout_p"], r["holdout_ok"] = np.nan, None            # untested, reported as such
        cent = raw_feat[m_disc].mean(0)
        r["known_or_new"], r["nearest_known"], r["known_sim"] = known_or_new(cent, protos)
        if egfr_cols and len(d_pat | h_pat) >= 5:
            burden = pd.Series({pt: ((a.patient_id == pt) & (a.pattern_assigned == c)).sum() / max(tissue.get(pt, np.nan), 1e-6)
                                for pt in pat_split.index})
            egfr = manifest.drop_duplicates("patient_id").set_index("patient_id")[egfr_cols[0]]
            ok = burden.notna() & egfr.reindex(burden.index).notna()
            if ok.sum() >= 5:
                rho, pv = spearmanr(burden[ok], egfr.reindex(burden.index)[ok])
                r["egfr_rho"], r["egfr_p"] = float(rho), float(pv)
        drop, weak = [], []
        if r["batch_auc"] > cfg.batch_auc_max:
            drop.append("scanner/stain batch effect")
        if r["damage_median"] > cfg.damage_frac_max:
            drop.append("near slide damage")
        if r["holdout_ok"] is False:
            drop.append("not reproduced in held-out patients")
        if p.n_patients < dcfg.min_patients:
            weak.append(f"only {p.n_patients} patients")
        if p.top_patient_share > dcfg.max_patient_share:
            weak.append("dominated by one patient")
        if not p.two_model_ok:
            weak.append("models disagree")
        if hits and r["stability_hits"] < cfg.stability_min_pass:
            weak.append("unstable under resampling")
        r["status"] = "drop" if drop else ("weak" if weak else "candidate")
        r["reasons"] = "; ".join(drop + weak)
        rows.append(r)
    return a, pats.merge(pd.DataFrame(rows), on="pattern")
