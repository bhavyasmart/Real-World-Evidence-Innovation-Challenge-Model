"""Turn whatever was read into OMOP-shaped tables: table inference, column/value maps, FHIR mapping."""
from __future__ import annotations
import re
from collections import Counter
import pandas as pd
from ..schema.omop import OMOP_TABLES


def infer_table(name: str, df: pd.DataFrame, table_map: dict | None = None) -> str | None:
    """Pick the OMOP table for a frame: explicit map, then file/sheet name, then column signature."""
    table_map = table_map or {}
    if name in table_map:
        return table_map[name]
    n = re.sub(r"^(omop|cdm|n3c)[_.]", "", name)
    if n in OMOP_TABLES:
        return n
    cols = set(df.columns)
    best, best_score = None, 0.0
    for t, spec in OMOP_TABLES.items():
        req = spec["required"]
        hit = len(cols & set(req)) / len(req)
        if hit == 1.0:
            score = len(cols & set(spec["cols"])) / len(spec["cols"]) + 1
            if score > best_score:
                best, best_score = t, score
    return best


def apply_maps(table: str, df: pd.DataFrame, column_map: dict | None, value_map: dict | None) -> pd.DataFrame:
    df = df.copy()
    cm = (column_map or {}).get(table, {})
    if cm:
        df = df.rename(columns={k.lower(): v for k, v in cm.items()})
    for col, mapping in ((value_map or {}).get(table, {}) or {}).items():
        if col in df.columns:
            m = {str(k).lower(): v for k, v in mapping.items()}
            df[col] = df[col].map(lambda x: m.get(str(x).strip().lower(), x) if pd.notna(x) else x)
    return df


# ------------------------------------------------------------------ FHIR -> OMOP
def _coding(cc: dict | None) -> tuple[str | None, str | None]:
    for c in (cc or {}).get("coding", []) or []:
        if c.get("code"):
            return c.get("system"), c.get("code")
    return None, None


def _ref_id(ref: dict | None) -> str | None:
    r = (ref or {}).get("reference")
    return r.split("/")[-1] if r else None


def fhir_to_omop(frames: dict[str, pd.DataFrame], crosswalk: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    """Map the common FHIR resources to OMOP tables. Unmapped codes get concept_id 0 and are counted."""
    ids: dict[str, int] = {}

    def pid(x):
        if x is None:
            return None
        return ids.setdefault(str(x), len(ids) + 1)

    def concept(cc):
        sysm, code = _coding(cc)
        return crosswalk.get(f"{sysm}|{code}", 0), code

    unmapped = Counter()
    rows: dict[str, list] = {k: [] for k in
                             ["person", "measurement", "condition_occurrence", "drug_exposure",
                              "procedure_occurrence", "visit_occurrence", "death"]}
    gender = {"male": 8507, "female": 8532}

    for r in frames.get("fhir:Patient", pd.DataFrame({"resource": []}))["resource"]:
        bd = r.get("birthDate")
        rows["person"].append(dict(person_id=pid(r.get("id")), person_source_value=r.get("id"),
                                   gender_concept_id=gender.get(r.get("gender"), 0),
                                   year_of_birth=int(bd[:4]) if bd else None, birth_datetime=bd))
        if r.get("deceasedDateTime"):
            rows["death"].append(dict(person_id=pid(r["id"]), death_date=r["deceasedDateTime"][:10]))

    for r in frames.get("fhir:Observation", pd.DataFrame({"resource": []}))["resource"]:
        cid, code = concept(r.get("code"))
        if cid == 0:
            unmapped[("Observation", code)] += 1
        vq = r.get("valueQuantity") or {}
        rows["measurement"].append(dict(
            person_id=pid(_ref_id(r.get("subject"))), measurement_concept_id=cid,
            measurement_date=(r.get("effectiveDateTime") or r.get("issued") or "")[:10] or None,
            value_as_number=vq.get("value"), unit_source_value=vq.get("unit") or vq.get("code"),
            measurement_source_value=code))

    for rtype, tbl, cc_col, date_keys, cc_key in [
        ("Condition", "condition_occurrence", "condition_concept_id", ("onsetDateTime", "recordedDate"), "code"),
        ("MedicationRequest", "drug_exposure", "drug_concept_id", ("authoredOn",), "medicationCodeableConcept"),
        ("MedicationStatement", "drug_exposure", "drug_concept_id", ("effectiveDateTime", "dateAsserted"), "medicationCodeableConcept"),
        ("Procedure", "procedure_occurrence", "procedure_concept_id", ("performedDateTime",), "code"),
    ]:
        date_col = {"condition_occurrence": "condition_start_date", "drug_exposure": "drug_exposure_start_date",
                    "procedure_occurrence": "procedure_date"}[tbl]
        for r in frames.get(f"fhir:{rtype}", pd.DataFrame({"resource": []}))["resource"]:
            cid, code = concept(r.get(cc_key))
            if cid == 0:
                unmapped[(rtype, code)] += 1
            d = next((r[k] for k in date_keys if r.get(k)), None)
            rows[tbl].append({"person_id": pid(_ref_id(r.get("subject") or r.get("patient"))),
                              cc_col: cid, date_col: d[:10] if d else None})

    for r in frames.get("fhir:Encounter", pd.DataFrame({"resource": []}))["resource"]:
        per = r.get("period") or {}
        rows["visit_occurrence"].append(dict(
            person_id=pid(_ref_id(r.get("subject"))), visit_concept_id=9201 if (r.get("class") or {}).get("code") == "IMP" else 9202,
            visit_start_date=(per.get("start") or "")[:10] or None, visit_end_date=(per.get("end") or "")[:10] or None))

    out = {k: pd.DataFrame(v) for k, v in rows.items() if v}
    rep = {"fhir_unmapped_codes": {f"{a}:{b}": n for (a, b), n in unmapped.most_common(50)},
           "fhir_patients": len(ids)}
    return out, rep
