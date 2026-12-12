"""Concept-set helpers: expand through concept_ancestor, pull dated events for a set."""
from __future__ import annotations
import pandas as pd

DOMAIN_TABLE = {
    "condition": ("condition_occurrence", "condition_concept_id", "condition_start_date"),
    "drug": ("drug_exposure", "drug_concept_id", "drug_exposure_start_date"),
    "procedure": ("procedure_occurrence", "procedure_concept_id", "procedure_date"),
}


def expand(ids: list[int], tables: dict[str, pd.DataFrame]) -> set[int]:
    out = set(ids)
    anc = tables.get("concept_ancestor")
    if anc is not None and len(anc):
        out |= set(anc.loc[anc["ancestor_concept_id"].isin(ids), "descendant_concept_id"].dropna().astype(int))
    return out


def set_ids(csets: dict, name: str, tables: dict) -> set[int]:
    return expand(csets["sets"][name]["concepts"], tables)


def events_for_set(tables: dict, csets: dict, name: str) -> pd.DataFrame:
    """Return DataFrame[person_id, date] of every event in the named concept set."""
    dom = csets["sets"][name]["domain"]
    tbl, ccol, dcol = DOMAIN_TABLE[dom]
    if tbl not in tables:
        return pd.DataFrame({"person_id": pd.Series(dtype="Int64"), "date": pd.Series(dtype="datetime64[ns]")})
    df = tables[tbl]
    keep = df[ccol].isin(list(set_ids(csets, name, tables)))
    return df.loc[keep, ["person_id", dcol]].rename(columns={dcol: "date"}).reset_index(drop=True)
