"""Normal can have more than one common look: Gaussian mixtures per (stain, structure) on the robust-scaled
nucleus measurements of the normal sample. Score = negative log-likelihood (higher = more unusual)."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from ..cells.measure import MEASURES
from ..config import Config
from ..utils import get_logger

log = get_logger()


def fit_normal_gmm(run_dir: str | Path, cfg: Config, max_components: int = 4) -> Path:
    run_dir = Path(run_dir)
    parts = [pd.read_parquet(p) for p in (run_dir / "cells").glob("*.parquet") if p.name != "normal_tiles.parquet"]
    cells = pd.concat([p for p in parts if len(p)], ignore_index=True)
    cells = cells[(cells.is_normal_sample == True) & (cells.split == "discovery")]  # noqa: E712
    models = {}
    for (stain, sid), g in cells.groupby(["stain", "structure_id"]):
        X = g[MEASURES].dropna()
        if len(X) < 100:
            continue
        mu, sd = X.median(), (X - X.median()).abs().median() * 1.4826 + 1e-6
        Z = ((X - mu) / sd).clip(-8, 8).to_numpy()
        fits = [GaussianMixture(k, covariance_type="full", random_state=cfg.runtime.seed, reg_covar=1e-3).fit(Z)
                for k in range(1, max_components + 1)]
        best = min(fits, key=lambda f: f.bic(Z))
        models[(stain, int(sid))] = dict(gmm=best, mu=mu, sd=sd, k=best.n_components)
        log.info("normal GMM %s/%s: %d components on %d cells", stain, sid, best.n_components, len(X))
    out = run_dir / "models" / "normal_gmm.pkl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(models, f)
    return out


def gmm_scores(models: dict, cells: pd.DataFrame) -> np.ndarray:
    s = np.full(len(cells), np.nan)
    for (stain, sid), idx in cells.groupby(["stain", "structure_id"]).indices.items():
        m = models.get((stain, int(sid)))
        if m is None:
            continue
        X = cells[MEASURES].iloc[idx]
        ok = X.notna().all(axis=1).to_numpy()
        Z = ((X[ok] - m["mu"]) / m["sd"]).clip(-8, 8).to_numpy()
        s[np.asarray(idx)[ok]] = -m["gmm"].score_samples(Z)
    return s
