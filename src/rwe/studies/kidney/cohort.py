"""Kidney study cohort (approach doc section 12). Definitions come from configs/studies/kidney.yaml."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ...transform.egfr import ckd_epi_2021
from ...transform.concepts import events_for_set
from ..common import Attrition, with_birth_date, sustained_first, finalise_followup


def compute_egfr(tables: dict, aki_days: int, csets: dict, cutoff: pd.DataFrame | None = None) -> pd.DataFrame:
    """Use only AKI known on or before each measurement. No future diagnosis can move the index.
    cutoff also excludes measurements and AKI after the specified index.
    """
    m = tables["measurement"]
    cr = m.loc[(m["analyte"] == "creatinine") & m["value_as_number"].notna(),
               ["person_id", "measurement_date", "value_as_number"]]
    p = with_birth_date(tables["person"])[["person_id", "site_id", "gender_concept_id", "birth_date"]]
    cr = cr.merge(p, on="person_id")
    age = (cr["measurement_date"] - cr["birth_date"]).dt.days / 365.25
    # CKD-EPI sex coefficient must not silently treat unknown sex as male.
    cr["egfr"] = np.nan
    known = cr["gender_concept_id"].isin([8507, 8532]) & age.ge(18) & cr["value_as_number"].gt(0)
    cr.loc[known, "egfr"] = ckd_epi_2021(cr.loc[known, "value_as_number"], age[known],
                                          cr.loc[known, "gender_concept_id"] == 8532)
    e = cr.rename(columns={"measurement_date": "date"}).groupby(["person_id", "site_id", "date"], as_index=False)["egfr"].median()
    e = e[e["egfr"].notna()].reset_index(drop=True)
    aki = events_for_set(tables, csets, "aki").rename(columns={"date": "aki_date"})
    if cutoff is not None:
        e = e.merge(cutoff[["person_id", "index_date"]], on="person_id")
        e = e[e["date"] <= e["index_date"]].drop(columns="index_date").reset_index(drop=True)
    if cutoff is not None and len(aki):
        aki = aki.merge(cutoff[["person_id", "index_date"]], on="person_id")
        aki = aki[aki["aki_date"] <= aki["index_date"]].drop(columns="index_date")
    if len(aki):                                   # causal lookback from each measurement
        j = e.reset_index().merge(aki, on="person_id")
        delta = (j["date"] - j["aki_date"]).dt.days
        bad = j.loc[delta.between(0, aki_days), "index"].unique()
        e = e.drop(index=bad).reset_index(drop=True)
    return e


def build_cohort(tables: dict, cfg, scfg: dict):
    c, csets = scfg["cohort"], cfg.concept_sets
    person = with_birth_date(tables["person"])
    att = Attrition(person.set_index("person_id")["site_id"])
    att.log("persons in data", person["person_id"])
    egfr = compute_egfr(tables, c["aki_exclusion_days"], csets)
    att.log("persons with >=1 creatinine eGFR (after AKI-proximity removal)", egfr["person_id"].unique())

    q = egfr[(egfr["egfr"] >= c["egfr_min"]) & (egfr["egfr"] <= c["egfr_max"])]
    t1 = q.groupby("person_id")["date"].min().rename("t1")
    q2 = q.merge(t1, on="person_id")
    q2 = q2[(q2["date"] - q2["t1"]).dt.days >= c["min_gap_days"]]
    coh = q2.groupby("person_id")["date"].min().rename("index_date").reset_index()
    att.log(f"two eGFR {c['egfr_min']}-60 at least {c['min_gap_days']} days apart", coh["person_id"])

    coh = coh.merge(egfr[["person_id", "date", "egfr"]].rename(columns={"date": "index_date", "egfr": "index_egfr"}),
                    on=["person_id", "index_date"])
    coh = coh.merge(person[["person_id", "site_id", "gender_concept_id", "birth_date"]], on="person_id")
    coh["age_at_index"] = (coh["index_date"] - coh["birth_date"]).dt.days / 365.25
    coh["sex_female"] = (coh["gender_concept_id"] == 8532).astype(int)
    coh = coh[coh["age_at_index"] >= c["age_min"]]
    att.log(f"age >= {c['age_min']}", coh["person_id"])

    w = egfr.merge(coh[["person_id", "index_date", "index_egfr"]], on="person_id")
    w["dd"] = (w["date"] - w["index_date"]).dt.days
    # exclusions: kidney failure before index (dialysis / transplant / sustained eGFR < 15)
    kf = pd.concat([events_for_set(tables, csets, s) for s in csets["kidney_failure_event_sets"]], ignore_index=True)
    kfm = kf.merge(coh[["person_id", "index_date"]], on="person_id")
    ex1 = set(kfm.loc[kfm["date"] <= kfm["index_date"], "person_id"])
    pre = w[w["dd"] <= 0]
    ex2 = set(sustained_first(pre, pre["egfr"] < c["kidney_failure_egfr"], c["confirm_gap_days"]).index)
    coh = coh[~coh["person_id"].isin(ex1 | ex2)]
    att.log("no kidney failure / dialysis / transplant before index", coh["person_id"])

    # outcome inside the horizon
    H = c["horizon_days"]
    w = w[w["person_id"].isin(coh["person_id"])]
    post = w[(w["dd"] > 0) & (w["dd"] <= H)]
    decline = sustained_first(post, post["egfr"] <= (1 - c["egfr_decline_fraction"]) * post["index_egfr"], c["confirm_gap_days"])
    low = sustained_first(post, post["egfr"] < c["kidney_failure_egfr"], c["confirm_gap_days"])
    kfp = kfm[(kfm["date"] > kfm["index_date"]) & ((kfm["date"] - kfm["index_date"]).dt.days <= H)]
    kfev = kfp.groupby("person_id")["date"].min()
    ev = pd.concat({"egfr40": decline, "kf_low_egfr": low, "kf_event": kfev}, axis=1)
    first = ev.min(axis=1)
    coh = coh.merge(first.rename("outcome_date"), left_on="person_id", right_index=True, how="left")
    coh["outcome"] = coh["outcome_date"].notna().astype(int)
    coh["outcome_type"] = coh["person_id"].map(
        lambda p: "+".join(k for k in ev.columns if p in ev.index and pd.notna(ev.at[p, k])) if p in ev.index else "")
    n_post = post.groupby("person_id").size()
    coh["followup_egfr_n"] = coh["person_id"].map(n_post).fillna(0).astype(int)
    coh["followup_signal"] = (coh["followup_egfr_n"] > 0).astype(int)

    coh = finalise_followup(coh.reset_index(drop=True), tables, H)
    att.log("primary analysis set (not lost to follow-up)", coh.loc[coh["in_primary"], "person_id"])
    keep = ["person_id", "site_id", "index_date", "age_at_index", "sex_female", "index_egfr", "outcome",
            "outcome_type", "outcome_date", "competing_death", "lost_to_followup", "in_primary",
            "followup_egfr_n", "followup_signal"]
    return coh[keep].reset_index(drop=True), att.frame()
