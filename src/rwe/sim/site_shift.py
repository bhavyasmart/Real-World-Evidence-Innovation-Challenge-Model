"""Simulated site shifts: stress tests built from real tables by degrading how a site records data.
Results from these are SIMULATIONS - label them so in every report."""
from __future__ import annotations
import numpy as np
import pandas as pd

DEFAULT_SHIFTS = [
    {"name": "sparse_labs", "thin_analytes": {"__all__": 0.4}},
    {"name": "no_uacr", "drop_analytes": ["uacr"]},
    {"name": "undercoded_conditions", "drop_condition_frac": 0.4},
    {"name": "drugs_not_captured", "drop_drug_frac": 0.8},
    {"name": "poor_acute_care_capture", "drop_visit_frac": {"frac": 0.5, "concepts": [9203, 9201, 262]}},
    {"name": "mostly_male_mix", "person_keep_frac_by_gender": {8507: 1.0, 8532: 0.4}},
]


def _drop_frac(df, frac, rng, mask=None):
    m = np.ones(len(df), bool) if mask is None else np.asarray(mask)
    drop = m & (rng.random(len(df)) < frac)
    return df[~drop].reset_index(drop=True)


def simulate_shift(tables: dict, source_site: str, spec: dict, seed: int, k: int) -> tuple[dict, str]:
    rng = np.random.default_rng(seed + k)
    new_site = f"{source_site}__sim_{spec['name']}"
    p = tables["person"]
    pids = set(p.loc[p["site_id"] == source_site, "person_id"])
    for g, frac in (spec.get("person_keep_frac_by_gender") or {}).items():
        gp = p[(p["site_id"] == source_site) & (p["gender_concept_id"] == g)]["person_id"]
        drop = set(gp[rng.random(len(gp)) > frac])
        pids -= drop
    out = {}
    for t, df in tables.items():
        if "person_id" in df.columns and "site_id" in df.columns:
            d = df[df["person_id"].isin(pids) & (df["site_id"] == source_site)].copy()
            d["person_id"] = d["person_id"] + (k + 1) * 10**17
            d["site_id"] = new_site
            out[t] = d.reset_index(drop=True)
        elif t == "concept_ancestor":
            out[t] = df
    m = out["measurement"]
    for a in spec.get("drop_analytes", []):
        m = m[m["analyte"] != a]
    for a, frac in (spec.get("thin_analytes") or {}).items():
        mask = (m["analyte"].notna() & (m["analyte"] != "creatinine")) if a == "__all__" else (m["analyte"] == a)
        m = _drop_frac(m, 1 - frac, rng, mask)
    out["measurement"] = m.reset_index(drop=True)
    if spec.get("drop_condition_frac") and "condition_occurrence" in out:
        out["condition_occurrence"] = _drop_frac(out["condition_occurrence"], spec["drop_condition_frac"], rng)
    if spec.get("drop_drug_frac") and "drug_exposure" in out:
        out["drug_exposure"] = _drop_frac(out["drug_exposure"], spec["drop_drug_frac"], rng)
    dv = spec.get("drop_visit_frac")
    if dv and "visit_occurrence" in out:
        v = out["visit_occurrence"]
        out["visit_occurrence"] = _drop_frac(v, dv["frac"], rng, v["visit_concept_id"].isin(dv["concepts"]))
    return out, new_site


def add_simulated_sites(tables: dict, specs: list[dict], seed: int = 0) -> tuple[dict, list[str]]:
    """Return tables for the simulated sites only (kept separate from real data on purpose)."""
    sites = sorted(tables["person"]["site_id"].unique())
    parts: dict[str, list] = {}
    names = []
    k = 0
    for s in sites:
        for spec in specs:
            sim, nm = simulate_shift(tables, s, spec, seed, k)
            k += 1
            names.append(nm)
            for t, df in sim.items():
                parts.setdefault(t, []).append(df)
    return {t: pd.concat(v, ignore_index=True) for t, v in parts.items()}, names
