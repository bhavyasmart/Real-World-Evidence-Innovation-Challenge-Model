"""Cancer-CARE cohort (approach doc section 8): adults with breast cancer starting systemic therapy.
Outcome = ED visit or inpatient admission in days [outcome_window_start_day, horizon] after index (all-cause).
Definitions are a STARTING PROPOSAL and need oncology review (see README)."""
from __future__ import annotations
import pandas as pd
import numpy as np
from ...transform.concepts import events_for_set
from ..common import Attrition, with_birth_date, finalise_followup


def systemic_events(tables, csets, names) -> tuple[pd.DataFrame, int]:
    ev = pd.concat([events_for_set(tables, csets, s) for s in names], ignore_index=True)
    n0 = len(ev)
    ev = ev.drop_duplicates(["person_id", "date"]).sort_values(["person_id", "date"]).reset_index(drop=True)
    return ev, n0 - len(ev)


def build_cohort(tables: dict, cfg, scfg: dict):
    c, csets = scfg["cohort"], cfg.concept_sets
    if "visit_occurrence" not in tables:
        raise ValueError("Cancer study needs visit_occurrence (ED / inpatient visits define the outcome)")
    person = with_birth_date(tables["person"])
    att = Attrition(person.set_index("person_id")["site_id"])
    att.log("persons in data", person["person_id"])

    dx = events_for_set(tables, csets, c["diagnosis_set"]).groupby("person_id")["date"].min().rename("first_dx")
    att.log("breast cancer diagnosis recorded", dx.index)

    tx, dup_removed = systemic_events(tables, csets, c["systemic_sets"])
    tx = tx.merge(dx, left_on="person_id", right_index=True)
    if c.get("require_dx_on_or_before_index", True):
        tx_after = tx[tx["date"] >= tx["first_dx"]]
    else:
        tx_after = tx
    idx = tx_after.groupby("person_id")["date"].min().rename("index_date").reset_index()
    att.log("systemic treatment start on/after diagnosis", idx["person_id"])

    # "new course": no systemic therapy in the prior gap window
    gap = c["new_course_gap_days"]
    chk = tx.merge(idx, on="person_id")
    d = (chk["index_date"] - chk["date"]).dt.days
    old = set(chk.loc[(d >= 1) & (d <= gap), "person_id"])
    idx = idx[~idx["person_id"].isin(old)]
    att.log(f"new course (no systemic therapy in prior {gap} days)", idx["person_id"])

    op = tables.get("observation_period")
    if op is not None and len(op) and c.get("min_prior_observation_days"):
        coverage = idx.merge(op, on="person_id")
        start, end = coverage["observation_period_start_date"], coverage["observation_period_end_date"]
        ok = ((coverage["index_date"] - start).dt.days >= c["min_prior_observation_days"]) & (end >= coverage["index_date"])
        idx = idx[idx.person_id.isin(coverage.loc[ok,"person_id"])]
        att.log(f"observed >= {c['min_prior_observation_days']} days before index", idx["person_id"])

    coh = idx.merge(person[["person_id", "site_id", "gender_concept_id", "birth_date"]], on="person_id")
    coh["age_at_index"] = (coh["index_date"] - coh["birth_date"]).dt.days / 365.25
    coh["sex_female"] = np.where(coh["gender_concept_id"].isin([8507,8532]), (coh["gender_concept_id"] == 8532).astype(int), np.nan)
    coh = coh[coh["age_at_index"] >= c["age_min"]]
    att.log(f"age >= {c['age_min']}", coh["person_id"])

    # outcome: acute-care visit in window (all-cause)
    v = tables["visit_occurrence"]
    v = v[v["visit_concept_id"].isin(c["outcome_visit_concepts"])][["person_id", "visit_start_date"]]
    j = v.merge(coh[["person_id", "index_date"]], on="person_id")
    dd = (j["visit_start_date"] - j["index_date"]).dt.days
    j = j[(dd >= c["outcome_window_start_day"]) & (dd <= c["horizon_days"])]
    first = j.groupby("person_id")["visit_start_date"].min().rename("outcome_date")
    coh = coh.merge(first, left_on="person_id", right_index=True, how="left")
    coh["outcome"] = coh["outcome_date"].notna().astype(int)
    coh["outcome_type"] = coh["outcome"].map({1: "acute_care_30d", 0: ""})

    coh = finalise_followup(coh.reset_index(drop=True), tables, c["horizon_days"])
    # follow-up signal: any record at/after the end of the window (proxy for capture completeness)
    coh["followup_signal"] = (~coh["lost_to_followup"].astype(bool)).astype(int)
    att.log("primary analysis set (follow-up complete)", coh.loc[coh["in_primary"], "person_id"])
    keep = ["person_id", "site_id", "index_date", "age_at_index", "sex_female", "outcome", "outcome_type",
            "outcome_date", "competing_death", "lost_to_followup", "in_primary", "followup_signal"]
    att.rows.append({"step": "[records, not persons] duplicate systemic treatment records removed", "site_id": "ALL", "persons": int(dup_removed)})
    return coh[keep].reset_index(drop=True), att.frame()
