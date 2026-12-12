"""Synthetic data for pipeline development. Writes each site in a DIFFERENT file format on purpose."""
from __future__ import annotations
from pathlib import Path
from . import kidney, cancer
from .io import write_site

FORMATS = ["csv", "parquet", "jsonl", "xlsx", "sqlite", "zip"]
GENERATORS = {"kidney": kidney, "cancer": cancer}


def make_synthetic(study: str, out_dir, cfg, n_per_site: int = 400, seed: int = 0, formats=None) -> list[dict]:
    mod = GENERATORS[study]
    formats = formats or FORMATS
    sources = []
    for i, (site, params) in enumerate(mod.DEFAULT_SITES.items()):
        tables = mod.generate_site(site, n_per_site, seed + i, params, cfg.concept_sets, cfg.measurements)
        fmt = formats[i % len(formats)]
        path = write_site(tables, Path(out_dir) / site, fmt)
        suffix = {"xlsx": ".xlsx", "sqlite": ".sqlite", "zip": ".zip"}.get(fmt, "")
        sources.append({"path": str(path) + suffix if suffix and not str(path).endswith(suffix) else str(path), "site_id": site, "format": fmt})
    return sources
