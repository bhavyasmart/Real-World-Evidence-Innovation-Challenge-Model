"""Helpers shared by every study: look-back windows, lab/flag features, follow-up status, attrition."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..transform.concepts import events_for_set


class Attrition:
    """CONSORT-style counts of persons remaining after each step, per site."""

    def __init__(self, site_of: pd.Series):
        self.site_of, self.rows = site_of, []

    def log(self, step: str, person_ids):
        ids = pd.Series(list(person_ids), dtype="Int64").dropna().unique()
        counts = self.site_of.reindex(ids).value_counts()
        self.rows.append({"step": step, "site_id": "ALL", "persons": int(len(ids))})
        self.rows += [{"step": step, "site_id": s, "persons": int(n)} for s, n in counts.items()]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def with_birth_date(person: pd.DataFrame) -> pd.DataFrame:
    p = person.copy()
    approx = pd.to_datetime(p["year_of_birth"].astype("float").round().astype("Int64").astype(str) + "-07-01", errors="coerce")
    p["birth_date"] = p["birth_datetime"].fillna(approx)
    return p


def sustained_first(df: pd.DataFrame, mask, gap_days: int) -> pd.Series:
    """Earliest confirming date of a 'sustained' condition: two flagged values >= gap_days apart."""
    f = df.loc[mask, ["person_id", "date"]]
    if f.empty:
        return pd.Series(dtype="datetime64[ns]", name="date")
    t1 = f.groupby("person_id")["date"].min().rename("t1")
    f = f.merge(t1, on="person_id")
    f = f[(f["date"] - f["t1"]).dt.days >= gap_days]
    return f.groupby("person_id")["date"].min()


def last_observed_date(tables: dict) -> pd.Series:
    """Per person: observation_period end when available (the site's own statement of coverage),
    otherwise the latest dated record of any kind."""
    parts = []
    for t, c in [("measurement", "measurement_date"), ("condition_occurrence", "condition_start_date"),
                 ("drug_exposure", "drug_exposure_start_date"), ("visit_occurrence", "visit_start_date"),
                 ("procedure_occurrence", "procedure_date"), ("observation", "observation_date")]:
        if t in tables and len(tables[t]):
            parts.append(tables[t].groupby("person_id")[c].max())
    rec = pd.concat(parts, axis=1).max(axis=1) if parts else pd.Series(dtype="datetime64[ns]")
    op = tables.get("observation_period")
    if op is not None and len(op):
        end = op.groupby("person_id")["observation_period_end_date"].max()
        return end.combine_first(rec)
    return rec


def in_window(df: pd.DataFrame, date_col: str, coh: pd.DataFrame, lookback: int, inclusive: bool) -> pd.DataFrame:
    """Rows of df dated within `lookback` days BEFORE each person's index date (leak-proof by construction)."""
    j = df.merge(coh[["person_id", "index_date"]], on="person_id", how="inner")
    d = (j["index_date"] - j[date_col]).dt.days
    keep = (d >= 0) & (d <= lookback) if inclusive else (d >= 1) & (d <= lookback)
    return j[keep].assign(days_before=d[keep])


def lab_features(tables, coh, analytes, how, lookback, inclusive) -> pd.DataFrame:
    if "measurement" not in tables:
        return pd.DataFrame({"person_id":coh.person_id.to_numpy(),**{a:np.nan for a in analytes}})
    m = tables["measurement"]
    m = m[m["analyte"].isin(analytes) & m["value_as_number"].notna()]
    w = in_window(m, "measurement_date", coh, lookback, inclusive).sort_values("measurement_date")
    if how == "last":
        agg = w.groupby(["person_id", "analyte"])["value_as_number"].last()
    elif how == "max":
        agg = w.groupby(["person_id", "analyte"])["value_as_number"].max()
    else:
        agg = w.groupby(["person_id", "analyte"])["value_as_number"].median()
    wide = agg.unstack("analyte").reindex(columns=analytes)
    return wide.reindex(coh["person_id"].values).reset_index().rename(columns={"index": "person_id"}) \
        .set_axis(["person_id"] + list(analytes), axis=1)


def event_counts(tables, csets, name, coh, lookback, inclusive) -> pd.Series:
    """Number of distinct event dates in the look-back, per cohort person (0 if none)."""
    ev = events_for_set(tables, csets, name)
    w = in_window(ev, "date", coh, lookback, inclusive).drop_duplicates(["person_id", "date"])
    return w.groupby("person_id").size().reindex(coh["person_id"].values, fill_value=0).astype(int).values


def subgroup_table(coh: pd.DataFrame, person: pd.DataFrame) -> pd.DataFrame:
    p = person[["person_id", "gender_concept_id", "race_concept_id", "ethnicity_concept_id"]]
    s = coh[["person_id", "site_id", "age_at_index"]].merge(p, on="person_id", how="left")
    s["age_band"] = pd.cut(s["age_at_index"], [0, 50, 65, 75, 200], right=False,
                           labels=["<50", "50-64", "65-74", "75+"]).astype(str)
    return s.drop(columns="age_at_index")


def finalise_followup(coh, tables, horizon, observed_fn_col="index_date"):
    """Adds competing_death, lost_to_followup. Observed = any record at/after index+horizon,
    or death inside the window. Patients lost without the outcome are excluded from the primary analysis."""
    last = last_observed_date(tables).rename("last_obs")
    coh = coh.merge(last, left_on="person_id", right_index=True, how="left")
    # If an observation-period table covers a patient, only a period containing
    # index counts; a disconnected later period cannot prove continuous follow-up.
    op = tables.get("observation_period")
    if op is not None and len(op):
        cov = coh[["person_id","index_date"]].merge(op,on="person_id")
        good = cov["observation_period_start_date"].le(cov["index_date"]) & cov["observation_period_end_date"].ge(cov["index_date"])
        covered = cov.loc[good].groupby("person_id")["observation_period_end_date"].max()
        has_op = coh.person_id.isin(op.person_id)
        coh.loc[has_op,"last_obs"] = coh.loc[has_op,"person_id"].map(covered)
    death = tables.get("death")
    if death is not None and len(death):
        d = death.groupby("person_id")["death_date"].min()
        coh["death_date"] = coh.person_id.map(d)
    else:
        coh["death_date"] = pd.NaT
    # A pre-index or index-day death is incompatible with a subsequent risk window.
    coh = coh.loc[coh.death_date.isna() | coh.death_date.gt(coh.index_date)].copy()
    # Events after death or outside known follow-up are not valid observed outcomes.
    invalid = coh.outcome_date.notna() & ((coh.death_date.notna() & coh.outcome_date.gt(coh.death_date))
                                             | (coh.last_obs.notna() & coh.outcome_date.gt(coh.last_obs)))
    coh.loc[invalid,"outcome_date"] = pd.NaT
    coh.loc[invalid,"outcome_type"] = ""
    coh["outcome"] = coh.outcome_date.notna().astype(int)
    end = coh.index_date + pd.Timedelta(days=horizon)
    observed = coh.last_obs.ge(end)
    died = coh.death_date.notna() & coh.death_date.le(end)
    # Death without event is a competing event, not a positive label.
    coh["competing_death"] = (died & coh.outcome.eq(0)).astype(int)
    coh["lost_to_followup"] = (coh.outcome.eq(0) & ~observed & ~died).astype(int)
    coh["in_primary"] = coh.lost_to_followup.eq(0)
    return coh.drop(columns=["last_obs","death_date"]).reset_index(drop=True)
