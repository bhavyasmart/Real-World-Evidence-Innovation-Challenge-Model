"""Write a site's tables in different formats, to exercise every ingestion path."""
from __future__ import annotations
import json, sqlite3, zipfile
from pathlib import Path
import pandas as pd


def _stringify(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in d.columns:
        if str(d[c].dtype).startswith("datetime"):
            d[c] = d[c].dt.strftime("%Y-%m-%d")
    return d


def write_site(tables: dict, out: Path, fmt: str):
    out = Path(out)
    tables = {k: _stringify(v) for k, v in tables.items()}
    if fmt == "csv":
        out.mkdir(parents=True, exist_ok=True)
        for t, df in tables.items():
            df.to_csv(out / f"{t}.csv", index=False)
    elif fmt == "parquet":
        out.mkdir(parents=True, exist_ok=True)
        for t, df in tables.items():
            df.to_parquet(out / f"{t}.parquet", index=False)
    elif fmt == "jsonl":
        out.mkdir(parents=True, exist_ok=True)
        for t, df in tables.items():
            df.to_json(out / f"{t}.jsonl", orient="records", lines=True, date_format="iso")
    elif fmt == "xlsx":
        out.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(out.with_suffix(".xlsx")) as xw:
            for t, df in tables.items():
                df.to_excel(xw, sheet_name=t[:31], index=False)
    elif fmt == "sqlite":
        out.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(out.with_suffix(".sqlite"))
        for t, df in tables.items():
            df.to_sql(t, con, index=False, if_exists="replace")
        con.close()
    elif fmt == "zip":
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
            for t, df in tables.items():
                z.writestr(f"{t}.csv", df.to_csv(index=False))
    else:
        raise ValueError(fmt)
    return out
