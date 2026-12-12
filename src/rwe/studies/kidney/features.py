"""Kidney features (approach doc section 13). Look-back is the 24 months up to and including index."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..common import lab_features, event_counts, in_window, subgroup_table
from .cohort import compute_egfr


def build_features(tables: dict, coh: pd.DataFrame, cfg, scfg: dict):
    f, c, csets = scfg["features"], scfg["cohort"], cfg.concept_sets
    L = c["lookback_days"]
    out = coh[["person_id", "site_id", "age_at_index", "sex_female", "index_egfr"]].rename(columns={"age_at_index": "age"}).copy()
    reg = [dict(name="age", kind="continuous", group="demographics", core=True),
           dict(name="sex_female", kind="binary", group="demographics", core=True),
           dict(name="index_egfr", kind="continuous", group="kidney", core=True)]

    # eGFR slope over the look-back (per year); needs >= 2 distinct dates
    e = compute_egfr(tables, c["aki_exclusion_days"], csets, cutoff=coh)
    w = in_window(e, "date", coh, L, inclusive=True)
    w["x"] = -w["days_before"] / 365.25
    g = w.assign(xy=w["x"] * w["egfr"], xx=w["x"] ** 2).groupby("person_id").agg(
        n=("x", "size"), sx=("x", "sum"), sy=("egfr", "sum"), sxy=("xy", "sum"), sxx=("xx", "sum"))
    den = g["n"] * g["sxx"] - g["sx"] ** 2
    slope = ((g["n"] * g["sxy"] - g["sx"] * g["sy"]) / den.where(den > 1e-9)).where(g["n"] >= 2)
    out["egfr_slope"] = out["person_id"].map(slope)
    reg.append(dict(name="egfr_slope", kind="continuous", group="kidney", core=False))

    labs = lab_features(tables, coh, f["analytes"], "median", L, True)
    hb_max = lab_features(tables, coh, ["hba1c"], "max", L, True)
    out = out.merge(labs, on="person_id", how="left")
    for a in f["analytes"]:
        reg.append(dict(name=a, kind="continuous", group="labs_vitals", core=False))

    for s in f["condition_sets"]:
        out[s] = (event_counts(tables, csets, s, coh, L, True) >= f["min_events"].get(s, 1)).astype(int)
        reg.append(dict(name=s, kind="binary", group="conditions", core=False))
    dm = event_counts(tables, csets, "diabetes", coh, L, True) >= 1
    a1c = hb_max["hba1c"].fillna(0).values >= f["hba1c_diabetes_threshold"]
    out["diabetes"] = (dm | a1c).astype(int)
    reg.append(dict(name="diabetes", kind="binary", group="conditions", core=False))
    for s in f["drug_sets"]:
        out[s] = (event_counts(tables, csets, s, coh, L, True) >= 1).astype(int)
        reg.append(dict(name=s, kind="binary", group="drugs", core=False))

    for a in f["analytes"]:
        out[f"{a}_missing"] = out[a].isna().astype(int)
    out["egfr_slope_missing"] = out["egfr_slope"].isna().astype(int)

    # sensitivity-only features: reflect how care is delivered, a likely source of site effects
    v = tables.get("visit_occurrence")
    sens = coh[["person_id", "site_id"]].copy()
    if v is not None and len(v):
        wv = in_window(v, "visit_start_date", coh, L, True).drop_duplicates(["person_id", "visit_start_date"])
        sens["n_visits"] = sens["person_id"].map(wv.groupby("person_id").size()).fillna(0).astype(int)
        sens["n_inpatient"] = sens["person_id"].map(wv[wv["visit_concept_id"] == csets["inpatient_visit"]].groupby("person_id").size()).fillna(0).astype(int)
    return out, reg, sens, subgroup_table(coh, tables["person"])
