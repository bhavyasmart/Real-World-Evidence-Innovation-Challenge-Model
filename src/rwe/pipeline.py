"""Orchestrator: ingest -> validate/harmonise -> stage -> cohort -> features -> audit -> splits -> manifest."""
from __future__ import annotations
import hashlib, json, logging, platform, shutil, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from . import __version__
from .config import Config
from .ingest import ingest_source
from .schema.omop import PERSON_TABLES, OMOP_TABLES
from .validate.checks import coerce_table, check_referential, quality_summary, SchemaError
from .transform.units import harmonise_measurements
from .studies import get_study
from .audit.feature_audit import audit_features
from .sim.site_shift import DEFAULT_SHIFTS, add_simulated_sites
from .split.splits import make_splits

log = logging.getLogger("rwe")


def _write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def sha256_path(p: Path) -> str:
    h = hashlib.sha256()
    files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
    for f in files:
        h.update(f.name.encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def staging_dir(cfg: Config) -> Path:
    return cfg.path("staging") / cfg.study_name


def out_dirs(cfg: Config):
    return cfg.path("processed") / cfg.study_name, cfg.path("reports") / cfg.study_name


# ------------------------------------------------------------------ stage 1: ingest + validate
def ingest_one(cfg: Config, src: dict) -> dict:
    site = src.get("site_id") or cfg["ingest"]["default_site_id"]
    ic = cfg["ingest"]
    path = Path(src["path"])
    path = path if path.is_absolute() else cfg.root / path
    tables, rep = ingest_source(path, cfg.crosswalk, src.get("table_map"), src.get("column_map"), src.get("value_map"))
    rep.update(site_id=site, input_sha256=sha256_path(path), errors=[], tables={})
    clean, rejects = {}, []
    for t, df in tables.items():
        try:
            c, r, tr = coerce_table(t, df, ic["min_date"], ic["max_date"])
        except SchemaError as e:
            if ic["strict"]:
                raise
            rep["errors"].append(str(e)); log.error("%s: %s", site, e)
            continue
        clean[t] = c; rep["tables"][t] = tr
        if len(r):
            rejects.append(r)
    if "measurement" in clean:
        clean["measurement"], rep["units"] = harmonise_measurements(clean["measurement"], cfg.measurements["analytes"])
    try:
        clean, orphan, rep["referential"] = check_referential(clean)
    except SchemaError as e:
        rep["errors"].append(str(e)); log.error("%s: %s", site, e)
        _write_json(rep, cfg.path("reports") / "ingest" / f"{site}.json")
        return rep
    if len(orphan):
        rejects.append(orphan)
    off = (zlib.crc32(site.encode()) % 10**5) * 10**12 if ic["namespace_person_ids"] else 0
    sd = staging_dir(cfg) / "omop" / site
    if sd.exists():
        shutil.rmtree(sd)
    sd.mkdir(parents=True)
    for t, df in clean.items():
        if t in PERSON_TABLES:
            df["person_id"] = df["person_id"] + off
        if t != "concept_ancestor":
            df.insert(0, "site_id", site)
        df.to_parquet(sd / f"{t}.parquet", index=False)
    rd = staging_dir(cfg) / "rejects" / site
    if rd.exists():
        shutil.rmtree(rd)
    rd.mkdir(parents=True)
    for r in rejects:
        r.astype(str).to_parquet(rd / f"{r['_table'].iloc[0]}.parquet", index=False)
    rep["person_id_offset"] = off
    rep["quality"] = quality_summary(clean)
    _write_json(rep, cfg.path("reports") / "ingest" / f"{site}.json")
    log.info("ingested %s (%s): %s", site, rep["format"], rep["tables_mapped"])
    return rep


def load_sources_file(path, root: Path) -> list[dict]:
    return yaml.safe_load(open(path))["sources"]


def load_staging(cfg: Config) -> dict[str, pd.DataFrame]:
    base = staging_dir(cfg) / "omop"
    if not base.exists() or not any(base.iterdir()):
        raise FileNotFoundError(f"No staged data in {base}. Run `rwe ingest` first.")
    out = {}
    for t in OMOP_TABLES:
        fs = sorted(base.glob(f"*/{t}.parquet"))
        if fs:
            out[t] = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return out


# ------------------------------------------------------------------ stage 2+: build study datasets
def build_study(cfg: Config, tables: dict | None = None, tag: str = "", write: bool = True) -> dict:
    t0 = time.time()
    tables = tables if tables is not None else load_staging(cfg)
    build_cohort, build_features = get_study(cfg.study_name)
    proc, rep = out_dirs(cfg)
    if tables["person"]["person_id"].isna().any() or tables["person"]["person_id"].duplicated().any():
        raise ValueError("Person identifiers are not unique across sites; review namespacing")
    cohort, attrition = build_cohort(tables, cfg, cfg.study)
    if cohort.empty:
        raise RuntimeError("Cohort is empty - check the attrition table and the concept sets.")
    features, registry, sens, subgroups = build_features(tables, cohort, cfg, cfg.study)
    per_site, summary, final, site_summary = audit_features(features, registry, cohort, cfg["audit"])
    keep = ["person_id", "site_id"]
    cols = []
    for f in final:
        cols.append(f)
        if f"{f}_missing" in features.columns:
            cols.append(f"{f}_missing")
    model = cohort[keep + ["index_date", "outcome", "in_primary"]].merge(features[["person_id"] + cols], on="person_id")
    splits, split_meta = make_splits(cohort, cfg["splits"]["temporal_test_fraction"])
    res = dict(cohort=cohort, features=features, model_table=model, attrition=attrition, audit_per_site=per_site,
               audit_summary=summary, site_summary=site_summary, sensitivity=sens, subgroups=subgroups,
               splits=splits, final_features=final, registry=registry, split_meta=split_meta)
    if write:
        sfx = f"_{tag}" if tag else ""
        proc.mkdir(parents=True, exist_ok=True); rep.mkdir(parents=True, exist_ok=True)
        for k in ["cohort", "features", "model_table", "sensitivity", "subgroups", "splits"]:
            res[k].to_parquet(proc / f"{k}{sfx}.parquet", index=False)
        for k in ["attrition", "audit_per_site", "audit_summary", "site_summary"]:
            res[k].to_csv(rep / f"{k}{sfx}.csv", index=False)
        _write_json({"study": cfg.study_name, "final_features": final, "registry": registry}, proc / f"final_features{sfx}.json")
        _write_json(split_meta, proc / f"splits{sfx}.json")
        if tag:
            _write_json({"label": "SIMULATION - not real cross-site evidence"}, rep / f"SIMULATION_LABEL{sfx}.json")
    res["seconds"] = round(time.time() - t0, 1)
    return res


def simulate(cfg: Config, specs=None) -> dict:
    tables = load_staging(cfg)
    sim_tables, names = add_simulated_sites(tables, specs or DEFAULT_SHIFTS, cfg.pipeline["seed"])
    res = build_study(cfg, sim_tables, tag="simulated")
    # compare availability of simulated sites to their source site
    ps = res["audit_per_site"].copy()
    ps["source_site"] = ps["site_id"].str.split("__sim_").str[0]
    ps["is_simulation"] = True
    ps.to_csv(out_dirs(cfg)[1] / "audit_per_site_simulated.csv", index=False)
    return {"simulated_sites": names, "n_cohort": len(res["cohort"])}


# ------------------------------------------------------------------ manifest
def write_manifest(cfg: Config, ingest_reports: list[dict], res: dict | None):
    import sys
    proc, rep = out_dirs(cfg)
    man = {"pipeline_version": __version__, "study": cfg.study_name, "config_sha256": cfg.fingerprint(),
           "seed": cfg.pipeline["seed"], "python": sys.version.split()[0], "platform": platform.platform(),
           "libs": {m: __import__(m).__version__ for m in ["pandas", "numpy", "pyarrow"]},
           "inputs": [{"site_id": r["site_id"], "path": r["path"], "sha256": r["input_sha256"], "format": r["format"],
                       "tables": r.get("tables_mapped"), "errors": r.get("errors")} for r in ingest_reports]}
    if res:
        man["outputs"] = {"cohort_rows": len(res["cohort"]), "primary_rows": int(res["cohort"]["in_primary"].sum()),
                          "outcome_rate_primary": float(res["cohort"].loc[res["cohort"]["in_primary"], "outcome"].mean()),
                          "final_features": res["final_features"], "build_seconds": res["seconds"]}
        for f in sorted(proc.glob("*.parquet")):
            man.setdefault("output_sha256", {})[f.name] = sha256_path(f)
    _write_json(man, rep / "manifest.json")
    return man
