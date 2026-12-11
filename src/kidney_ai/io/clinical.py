"""Load any tabular clinical/metadata file and attach it to the slide manifest."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path, low_memory=False)
    elif ext == ".tsv":
        df = pd.read_csv(path, sep="\t", low_memory=False)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif ext == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported table type: {ext}")
    return clean_columns(df)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"[^0-9a-zA-Z]+", "_", str(c)).strip("_").lower() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            conv = pd.to_numeric(df[c], errors="coerce")
            if conv.notna().mean() > 0.9:
                df[c] = conv
    return df


def _norm_key(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().str.replace(r"\.[a-z]{3,4}$", "", regex=True)


def attach_clinical(manifest: pd.DataFrame, table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Left-join `table` onto the manifest on the first key pair that matches. Columns get a clin_ prefix."""
    table = clean_columns(table)
    aliases = {"patient_id": ["patient_id", "participant_id", "kpmp_id", "subject_id", "case_id"],
               "slide_id": ["slide_id", "file_name", "filename", "image_id", "file"]}
    for key in keys:
        man_key = key if key in manifest.columns else "patient_id"
        for cand in aliases.get(key, [key]):
            if cand in table.columns:
                t = table.drop_duplicates(cand).copy()
                t["_k"] = _norm_key(t[cand])
                m = manifest.copy()
                m["_k"] = _norm_key(m[man_key])
                if m["_k"].isin(t["_k"]).any():
                    t = t.drop(columns=[cand]).rename(columns=lambda c: c if c == "_k" else f"clin_{c}")
                    out = m.merge(t, on="_k", how="left").drop(columns="_k")
                    return out
    return manifest


def find_column(df: pd.DataFrame, *needles: str) -> str | None:
    for c in df.columns:
        if all(n in c for n in needles):
            return c
    return None


def mark_reference(manifest: pd.DataFrame, values: list[str], column: str | None = None) -> pd.DataFrame:
    """Flag healthy-reference slides (KPMP reference tissue) from any clinical column."""
    manifest = manifest.copy()
    manifest["is_reference"] = False
    cols = [column] if column else [c for c in manifest.columns if c.startswith("clin_")]
    vals = [v.lower() for v in values]
    for c in cols:
        if c in manifest.columns:
            s = manifest[c].astype(object).where(manifest[c].notna(), "").astype(str).str.lower()
            hit = s.apply(lambda t: any(v in str(t) for v in vals))
            manifest["is_reference"] |= hit
    return manifest
