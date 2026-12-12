"""Leave-site-out and temporal splits. Fixed here, before any modelling, so choices cannot follow results."""
from __future__ import annotations
import pandas as pd


def make_splits(cohort: pd.DataFrame, test_fraction: float):
    c = cohort[["person_id", "site_id", "index_date"]].copy()
    cutoff = c["index_date"].quantile(1 - test_fraction)
    c["temporal_partition"] = (c["index_date"] > cutoff).map({True: "test", False: "train"})
    sites = sorted(c["site_id"].unique())
    folds = [{"fold": i, "test_site": s, "train_sites": [x for x in sites if x != s]} for i, s in enumerate(sites)]
    meta = {"temporal_cutoff": str(cutoff.date()), "n_sites": len(sites), "folds": folds,
            "note": "Keep a patient's records within one partition. Leave-site-out needs >= 2 sites."}
    return c[["person_id", "site_id", "temporal_partition"]], meta
