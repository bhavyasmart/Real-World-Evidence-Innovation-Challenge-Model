"""Feature audit (approach doc section 14 step 3/4): availability per feature per site -> final feature list."""
from __future__ import annotations
import pandas as pd


def audit_features(features: pd.DataFrame, registry: list[dict], cohort: pd.DataFrame, audit_cfg: dict):
    thr, maj = audit_cfg["min_availability"], audit_cfg["majority_fraction"]
    rows = []
    for r in registry:
        for site, g in features.groupby("site_id"):
            col = g[r["name"]]
            if r["kind"] == "continuous":
                avail, ok = float(col.notna().mean()), bool(col.notna().mean() >= thr)
            else:                                   # binary / count: site "has" it if any positive record
                avail, ok = float((col > 0).mean()), bool((col > 0).any())
            rows.append(dict(feature=r["name"], group=r["group"], kind=r["kind"], site_id=site,
                             n=len(g), availability=round(avail, 4), site_pass=ok))
    per_site = pd.DataFrame(rows)
    summ = per_site.groupby(["feature", "group", "kind"], sort=False).agg(
        n_sites=("site_id", "nunique"), sites_passing=("site_pass", "sum"), min_avail=("availability", "min"),
        mean_avail=("availability", "mean")).reset_index()
    summ["share_sites_passing"] = summ["sites_passing"] / summ["n_sites"]
    core = {r["name"] for r in registry if r.get("core")}
    summ["core"] = summ["feature"].isin(core)
    summ["included"] = summ["core"] | (summ["share_sites_passing"] > maj)
    final = summ.loc[summ["included"], "feature"].tolist()

    c = cohort.groupby("site_id").agg(
        n_cohort=("person_id", "size"), outcome_rate=("outcome", "mean"),
        followup_signal=("followup_signal", "mean"), lost_to_followup=("lost_to_followup", "mean"),
        competing_death=("competing_death", "mean")).round(4).reset_index()
    return per_site, summ, final, c
