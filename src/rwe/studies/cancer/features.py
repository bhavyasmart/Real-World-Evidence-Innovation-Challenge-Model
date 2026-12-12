"""Cancer-CARE features (section 9). ONLY information strictly before the index date is used,
except the regimen started ON the index date (the planned treatment, known at prediction time)."""
from __future__ import annotations
import pandas as pd
from ..common import lab_features, event_counts, in_window, subgroup_table
from ...transform.concepts import events_for_set


def build_features(tables: dict, coh: pd.DataFrame, cfg, scfg: dict):
    f, c, csets = scfg["features"], scfg["cohort"], cfg.concept_sets
    L = c["lookback_days"]
    out = coh[["person_id", "site_id", "age_at_index", "sex_female"]].rename(columns={"age_at_index": "age"}).copy()
    reg = [dict(name="age", kind="continuous", group="demographics", core=True),
           dict(name="sex_female", kind="binary", group="demographics", core=True)]

    for s in f["regimen_sets"]:                       # regimen flags: drugs given on the index date
        ev = events_for_set(tables, csets, s).merge(coh[["person_id", "index_date"]], on="person_id")
        hit = set(ev.loc[ev["date"] == ev["index_date"], "person_id"])
        out[f"regimen_{s}"] = out["person_id"].isin(hit).astype(int)
        reg.append(dict(name=f"regimen_{s}", kind="binary", group="treatment", core=False))
    out["n_regimen_classes"] = out[[f"regimen_{s}" for s in f["regimen_sets"]]].sum(axis=1)
    reg.append(dict(name="n_regimen_classes", kind="count", group="treatment", core=False))

    labs = lab_features(tables, coh, f["lab_analytes"], f["lab_agg"], L, inclusive=False)
    out = out.merge(labs, on="person_id", how="left")
    for a in f["lab_analytes"]:
        out[f"{a}_missing"] = out[a].isna().astype(int)
        reg.append(dict(name=a, kind="continuous", group="labs", core=False))

    for s in f["condition_sets"]:
        out[s] = (event_counts(tables, csets, s, coh, L, inclusive=False) >= 1).astype(int)
        reg.append(dict(name=s, kind="binary", group="conditions", core=False))
    for s in f["drug_sets"]:
        out[s] = (event_counts(tables, csets, s, coh, L, inclusive=False) >= 1).astype(int)
        reg.append(dict(name=s, kind="binary", group="medications", core=False))

    v = tables["visit_occurrence"]
    va = v[v["visit_concept_id"].isin(f["acute_visit_concepts"])]
    w = in_window(va, "visit_start_date", coh, L, inclusive=False).drop_duplicates(["person_id", "visit_start_date"])
    out["prior_acute_n"] = out["person_id"].map(w.groupby("person_id").size()).fillna(0).astype(int)
    reg.append(dict(name="prior_acute_n", kind="count", group="prior_acute_care", core=False))

    sens = coh[["person_id", "site_id"]].copy()
    wv = in_window(v, "visit_start_date", coh, L, inclusive=False).drop_duplicates(["person_id", "visit_start_date"])
    sens["n_visits_any"] = sens["person_id"].map(wv.groupby("person_id").size()).fillna(0).astype(int)
    return out, reg, sens, subgroup_table(coh, tables["person"])
