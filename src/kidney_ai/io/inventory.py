"""Stage B: find every usable input (any supported type), probe it, infer stain/patient, lock the patient split."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ..config import Config
from ..utils import get_logger, read_json, stable_hash01, write_json
from .clinical import attach_clinical, load_table, mark_reference
from .readers import open_slide

log = get_logger()

_STAIN_TOKENS = {
    "H&E": {"he", "hne", "h&e", "hande", "hematoxylin"},
    "PAS": {"pas", "pasm"},
    "Trichrome": {"trichrome", "tri", "mtc", "masson"},
    "Silver": {"silver", "jones", "ams", "gms"},
}
_NOISE_TOKENS = re.compile(r"^\d+of\d+$")


def _tokens(stem: str) -> list[str]:
    return [t for t in re.split(r"[^0-9a-zA-Z&]+", stem.lower()) if t]


def infer_stain(stem: str, extra: dict | None = None) -> str:
    toks = _tokens(stem)
    table = {k: set(v) for k, v in _STAIN_TOKENS.items()}
    for tok, stain in (extra or {}).items():
        table.setdefault(stain, set()).add(tok.lower())
    for stain, names in table.items():
        if any(t in names for t in toks):
            return stain
    return "unknown"


def infer_patient(stem: str, regex: str | None, extra_stain_tokens: dict | None = None) -> str:
    if regex:
        m = re.search(regex, stem)
        if m:
            return m.group(1)
    all_stain = set().union(*_STAIN_TOKENS.values()) | {t.lower() for t in (extra_stain_tokens or {})}
    keep = [t for t in _tokens(stem) if t not in all_stain and not _NOISE_TOKENS.match(t)]
    return "_".join(keep) or stem


def discover_files(root: Path, cfg: Config) -> list[Path]:
    exts = {e.lower() for e in cfg.data.slide_exts + cfg.data.image_exts}
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def discover_tables(root: Path, cfg: Config) -> list[Path]:
    if root.is_file():
        return []
    exts = {e.lower() for e in cfg.data.table_exts}
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _probe(path: Path, cfg: Config) -> dict:
    row = {"path": str(path), "slide_id": path.stem, "size_mb": round(path.stat().st_size / 1e6, 2)}
    try:
        with open_slide(path, cfg.data.assumed_mpp) as r:
            meta = r.metadata()
            row.update(width=r.width, height=r.height, mpp=r.mpp, n_levels=len(r.level_dimensions),
                       vendor=meta.get("vendor"), scanner=meta.get("scanner") or meta.get("vendor"),
                       objective=meta.get("objective"), scan_date=meta.get("scan_date"),
                       kind="image" if path.suffix.lower() in cfg.data.image_exts else "wsi",
                       ok=True, error="")
            if r.mpp is None:
                row["mpp"] = cfg.data.assumed_mpp
                row["mpp_assumed"] = True
    except Exception as e:  # broken file: record and move on
        row.update(ok=False, error=str(e)[:300], kind="unknown")
    return row


def build_manifest(input_path: str | Path, cfg: Config) -> pd.DataFrame:
    root = Path(input_path)
    files = discover_files(root, cfg)
    log.info("inventory: %d candidate image files under %s", len(files), root)
    with ThreadPoolExecutor(cfg.data.probe_workers) as ex:
        rows = list(ex.map(lambda p: _probe(p, cfg), files))
    m = pd.DataFrame(rows)
    if m.empty:
        raise RuntimeError(f"No images found in {root}")
    # unique slide ids even if two folders hold the same file name
    dup = m.slide_id.duplicated(keep=False)
    if dup.any():
        m.loc[dup, "slide_id"] = [f"{Path(p).parent.name}__{s}" for p, s in zip(m.path[dup], m.slide_id[dup])]
    stems = [Path(p).stem for p in m.path]
    m["stain"] = [infer_stain(s, cfg.data.stain_map) for s in stems]
    m["patient_id"] = [infer_patient(s, cfg.data.patient_regex, cfg.data.stain_map) for s in stems]
    m["site"] = m.get("site", "unknown")
    if "scanner" not in m:
        m["scanner"] = "unknown"
    m["scanner"] = m["scanner"].fillna("unknown").astype(str)

    # optional overrides: manifest csv (slide_id + any of patient_id/stain/scanner/site/...)
    if cfg.data.manifest_csv:
        o = load_table(cfg.data.manifest_csv)
        if "slide_id" in o.columns:
            o = o.drop_duplicates("slide_id").set_index("slide_id")
            for col in o.columns:
                m[col] = m["slide_id"].map(o[col]).where(m["slide_id"].isin(o.index), m.get(col))
    # clinical tables: explicit path, or any table lying next to the images
    tables = [Path(cfg.data.clinical_path)] if cfg.data.clinical_path else discover_tables(root, cfg)
    for t in tables:
        try:
            m = attach_clinical(m, load_table(t), cfg.data.clinical_keys)
        except Exception as e:
            log.warning("clinical table %s skipped: %s", t, e)
    m = mark_reference(m, cfg.data.reference_values, cfg.data.reference_column)
    return m


def assign_split(m: pd.DataFrame, cfg: Config, out_dir: str | Path) -> pd.DataFrame:
    """Patient-level split, locked on first creation. New patients are assigned by a stable hash,
    so a patient never moves between discovery and held-out sets."""
    path = Path(out_dir) / "split.json"
    locked = read_json(path) if path.exists() else {}
    frac = cfg.data.holdout_frac
    patients = sorted(m.patient_id.unique())
    for p in patients:
        if p not in locked:
            locked[p] = "holdout" if stable_hash01(p, cfg.runtime.seed) < frac else "discovery"
    if frac > 0 and not path.exists() and len(patients) >= 5 and "holdout" not in {locked[p] for p in patients}:
        locked[min(patients, key=lambda p: stable_hash01(p, cfg.runtime.seed))] = "holdout"
    write_json(locked, path)
    m = m.copy()
    m["split"] = m.patient_id.map(locked)
    return m
