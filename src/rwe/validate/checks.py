"""Type coercion, required-field checks, date sanity, duplicate keys, referential integrity.
Bad rows are never silently dropped: they go to a rejects table with a reason, and are counted."""
from __future__ import annotations
import pandas as pd
import numpy as np
from ..schema.omop import OMOP_TABLES, EVENT_TABLES


class SchemaError(Exception):
    pass


def _coerce(s: pd.Series, kind: str) -> pd.Series:
    if kind == "int":
        return pd.to_numeric(s, errors="coerce").round().astype("Int64")
    if kind == "float":
        return pd.to_numeric(s, errors="coerce").astype("float64")
    if kind == "date":
        d = pd.to_datetime(s, errors="coerce", utc=True, format="mixed")
        return d.dt.tz_localize(None).dt.normalize()
    return s.astype("object").where(s.notna(), None).map(lambda x: None if x is None else str(x).strip())


def coerce_table(name: str, df: pd.DataFrame, min_date="1900-01-01", max_date="2100-01-01"):
    """Return (clean_df, rejects_df, report). Raises SchemaError if required columns are absent."""
    spec = OMOP_TABLES[name]
    if len(df) == 0:                                  # an empty table is valid (e.g. a site with no deaths)
        df = pd.DataFrame({c: pd.Series(dtype="object") for c in spec["cols"]})
    missing = [c for c in spec["required"] if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing required columns {missing}")
    df = df.copy()
    report = {"rows_in": len(df)}
    for col, kind in spec["cols"].items():
        df[col] = _coerce(df[col], kind) if col in df.columns else pd.NA if kind != "float" else np.nan
        if col not in df.columns or df[col].isna().all():
            df[col] = _coerce(pd.Series([None] * len(df), index=df.index, dtype="object"), kind)
    df = df[list(spec["cols"])]

    reason = pd.Series("", index=df.index)
    for c in spec["required"]:
        reason = reason.mask(df[c].isna() & (reason == ""), f"null_or_invalid_{c}")
    for c, kind in spec["cols"].items():
        if kind == "date":
            bad = df[c].notna() & ((df[c] < pd.Timestamp(min_date)) | (df[c] > pd.Timestamp(max_date)))
            reason = reason.mask(bad & (reason == ""), f"date_out_of_range_{c}")
    rejects = df[reason != ""].assign(_reject_reason=reason[reason != ""], _table=name)
    clean = df[reason == ""].copy()

    if spec["pk"]:
        dup = clean.duplicated(spec["pk"], keep="first")
        report["duplicate_keys_dropped"] = int(dup.sum())
        clean = clean[~dup]
    report.update(rows_clean=len(clean), rows_rejected=len(rejects),
                  reject_reasons=rejects["_reject_reason"].value_counts().to_dict() if len(rejects) else {})
    return clean.reset_index(drop=True), rejects, report


def check_referential(tables: dict[str, pd.DataFrame]):
    """Drop event rows whose person_id is not in person. Returns (tables, rejects, report)."""
    if "person" not in tables:
        raise SchemaError("No person table: cannot build any cohort without it")
    known = set(tables["person"]["person_id"].dropna())
    rejects, rep = [], {}
    for t in EVENT_TABLES:
        if t in tables:
            orphan = ~tables[t]["person_id"].isin(known)
            if orphan.any():
                rejects.append(tables[t][orphan].assign(_reject_reason="orphan_person_id", _table=t))
                tables[t] = tables[t][~orphan].reset_index(drop=True)
            rep[t] = int(orphan.sum())
    return tables, (pd.concat(rejects, ignore_index=True) if rejects else pd.DataFrame()), {"orphans_dropped": rep}


def quality_summary(tables: dict[str, pd.DataFrame]) -> dict:
    """Row counts and per-column completeness - feeds the data quality report."""
    out = {}
    for t, df in tables.items():
        out[t] = {"rows": len(df),
                  "completeness": {c: round(float(df[c].notna().mean()), 4) for c in df.columns if len(df)}}
    return out
