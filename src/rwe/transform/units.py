"""Map codes to analytes, convert units to one standard, flag implausible values."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd


def norm_unit(u) -> str | None:
    if u is None or (isinstance(u, float) and np.isnan(u)) or pd.isna(u):
        return None
    u = str(u).strip().lower().replace("µ", "u").replace("μ", "u")
    return re.sub(r"\s+", "", u) or None


def _apply_conv(values: pd.Series, conv) -> pd.Series:
    if isinstance(conv, (list, tuple)):
        return values * conv[0] + conv[1]
    return values * conv


def harmonise_measurements(meas: pd.DataFrame, analytes: dict):
    """Adds `analyte`; converts value_as_number to each analyte's target unit; returns (df, report)."""
    m = meas.copy()
    cid_to_an = {c: a for a, s in analytes.items() for c in s["concept_ids"]}
    loinc_to_an = {l: a for a, s in analytes.items() for l in s.get("loinc", [])}
    alias_to_an = {al.lower(): a for a, s in analytes.items() for al in s.get("aliases", [])}

    cid = m["measurement_concept_id"]
    m["analyte"] = cid.map(cid_to_an)
    # rescue rows with no usable concept id via LOINC code or alias found in the source value
    need = m["analyte"].isna() & (cid.isna() | (cid == 0))
    src = m["measurement_source_value"].astype("object").where(m["measurement_source_value"].notna(), None)
    rescued = src[need].map(lambda x: loinc_to_an.get(str(x).strip()) or alias_to_an.get(str(x).strip().lower()) if x else None)
    m.loc[need, "analyte"] = rescued
    m["analyte"] = m["analyte"].astype("object")
    first_id = {a: s["concept_ids"][0] for a, s in analytes.items()}
    fill = need & m["analyte"].notna()
    m.loc[fill, "measurement_concept_id"] = m.loc[fill, "analyte"].map(first_id).astype("Int64")

    rep = {"rescued_by_source_value": int(fill.sum()), "analytes": {}}
    unit = m["unit_source_value"].map(norm_unit)
    for a, spec in analytes.items():
        idx = m.index[m["analyte"] == a]
        if not len(idx):
            continue
        tgt = norm_unit(spec["target_unit"])
        convs = {norm_unit(k): v for k, v in spec["conversions"].items()}
        u = unit.loc[idx].copy()
        # Unit concept IDs are usable only if a vocabulary-reviewed mapping is configured.
        mapping = {int(k):norm_unit(v) for k,v in spec.get("unit_concept_ids",{}).items()}
        if mapping and "unit_concept_id" in m:
            coded = m.loc[idx,"unit_concept_id"].map(mapping)
            conflict = u.notna() & coded.notna() & u.ne(coded)
            u = u.fillna(coded).mask(conflict,"__conflict__")
        vals = m.loc[idx, "value_as_number"].copy()
        out = pd.Series(np.nan, index=idx)
        n_unknown = n_missing_unit = n_conv = 0
        for uv, sub in u.groupby(u.fillna("__missing__")):
            ids = sub.index
            if uv == "__missing__":
                # Missing unit is not proof of target unit. Exclude the value and log it.
                n_missing_unit += len(ids)
            elif uv in convs:
                out.loc[ids] = _apply_conv(vals.loc[ids], convs[uv])
                n_conv += len(ids) if uv != tgt else 0
            else:
                n_unknown += len(ids)                           # unit we cannot convert -> value removed
        lo, hi = spec["plausible"]
        implaus = out.notna() & ((out < lo) | (out > hi))
        out[implaus] = np.nan
        m.loc[idx, "value_as_number"] = out
        m.loc[idx, "unit_source_value"] = m.loc[idx,"unit_source_value"].where(out.isna(),tgt)
        rep["analytes"][a] = {"rows": len(idx), "converted": int(n_conv), "unit_missing_value_removed": int(n_missing_unit),
                              "unit_unknown_value_removed": int(n_unknown), "implausible_removed": int(implaus.sum()),
                              "units_seen": {str(k): int(v) for k, v in u.fillna("(missing)").value_counts().items()}}
    return m, rep
