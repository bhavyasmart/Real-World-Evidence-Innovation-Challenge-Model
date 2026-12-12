"""Ingestion: any source -> raw OMOP-shaped tables (still untyped)."""
from __future__ import annotations
import logging
import pandas as pd
from .readers import read_any, detect_format, formats_inside
from .mappers import infer_table, apply_maps, fhir_to_omop

log = logging.getLogger(__name__)


def ingest_source(path, crosswalk: dict | None = None, table_map=None, column_map=None, value_map=None):
    """Read one source (file/folder/zip/db/FHIR) and return ({omop_table: df}, report)."""
    frames = read_any(path)
    report: dict = {"path": str(path), "format": detect_format(path), "formats_inside": formats_inside(path), "tables_found": sorted(frames),
                    "unmapped_tables": []}
    tables: dict[str, list[pd.DataFrame]] = {}

    fhir = {k: v for k, v in frames.items() if k.startswith("fhir:")}
    if fhir:
        mapped, rep = fhir_to_omop(fhir, crosswalk or {})
        report.update(rep)
        for t, df in mapped.items():
            tables.setdefault(t, []).append(df.astype(object))

    for name, df in frames.items():
        if name.startswith("fhir:"):
            continue
        t = infer_table(name, df, table_map)
        if t is None:
            report["unmapped_tables"].append({"name": name, "columns": list(df.columns)[:30], "rows": len(df)})
            log.warning("Could not map table '%s' to OMOP (columns: %s)", name, list(df.columns)[:10])
            continue
        tables.setdefault(t, []).append(apply_maps(t, df, column_map, value_map))

    out = {t: (pd.concat(v, ignore_index=True) if len(v) > 1 else v[0]) for t, v in tables.items()}
    report["tables_mapped"] = {t: len(df) for t, df in out.items()}
    return out, report
