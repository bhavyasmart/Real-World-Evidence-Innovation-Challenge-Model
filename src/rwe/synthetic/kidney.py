"""Synthetic OMOP-style kidney data with deliberate site differences. NOT clinically valid:
only for building/testing the pipeline. Never use for performance claims."""
from __future__ import annotations
import numpy as np
import pandas as pd

BASE = pd.Timestamp("2017-01-01")
DEFAULT_SITES = {
    "site_a": dict(tests_per_year=3.0, uacr_frac=0.55, creat_unit="mg/dL", uacr_unit="mg/g", cond_rec=0.95, drug_rec=0.9, loss_frac=0.10, g_per_l=False),
    "site_b": dict(tests_per_year=1.5, uacr_frac=0.15, creat_unit="umol/L", uacr_unit="mg/g", cond_rec=0.85, drug_rec=0.8, loss_frac=0.20, g_per_l=True),
    "site_c": dict(tests_per_year=2.5, uacr_frac=0.40, creat_unit="mg/dL", uacr_unit="mg/mmol", cond_rec=0.55, drug_rec=0.9, loss_frac=0.15, g_per_l=False),
    "site_d": dict(tests_per_year=2.0, uacr_frac=0.05, creat_unit="mg/dL", uacr_unit="mg/g", cond_rec=0.90, drug_rec=0.3, loss_frac=0.25, g_per_l=False),
}
LABS = {  # analyte: (mean, sd, unit, availability)
    "potassium": (4.5, 0.5, "mmol/L", 0.9), "bicarbonate": (24, 3, "mmol/L", 0.6), "albumin": (4.0, 0.4, "g/dL", 0.6),
    "calcium": (9.3, 0.5, "mg/dL", 0.6), "phosphate": (3.8, 0.6, "mg/dL", 0.5), "hemoglobin": (12.5, 1.5, "g/dL", 0.7),
    "hba1c": (6.4, 1.0, "%", 0.6), "sbp": (135, 18, "mmHg", 0.7), "bmi": (29, 5, "kg/m2", 0.6)}


def _scr(egfr, age, female):
    k = np.where(female, 0.7, 0.9); a = np.where(female, -0.241, -0.302)
    f = 142 * 0.9938 ** age * np.where(female, 1.012, 1.0)
    hi = k * (f / egfr) ** (1 / 1.2)
    lo = k * (egfr / f) ** (1 / a)
    return np.where(hi > k, hi, lo)


def generate_site(site_id: str, n: int, seed: int, p: dict, csets: dict, mcfg: dict) -> dict:
    rng = np.random.default_rng(seed)
    S = csets["sets"]; cid = lambda a: mcfg["analytes"][a]["concept_ids"][0]
    ids = np.arange(1, n + 1)
    age = rng.integers(p.get("age_min",40), p.get("age_max",86), n); female = rng.random(n) < 0.5
    base = rng.uniform(18, 75, n)
    dm, htn, hf, cvd = (rng.random(n) < q for q in (0.4, 0.7, 0.2, 0.25))
    uacr = np.exp(rng.normal(4.5 + 0.6 * dm, 1.2))
    risk = 1 / (1 + np.exp(-(p.get("risk_offset",0.) + 0.045 * (45 - base) + 0.5 * np.log(uacr / 100) + 0.4 * dm + 0.01 * (age - 65))))
    prog = rng.random(n) < risk
    slope = np.where(prog, -rng.normal(20, 5, n), rng.normal(-1.5, 1.5, n))
    ref = BASE + pd.to_timedelta(rng.integers(0, 1800, n), unit="D")
    end_t = np.where(rng.random(n) < p["loss_frac"], rng.uniform(-1, 1.5, n), 3.6)
    death_t = np.where(rng.random(n) < 0.06, rng.uniform(0.2, 3.5, n), np.inf)
    end_t = np.minimum(end_t, death_t)
    def date(i, t):
        t = np.asarray(t, dtype=float)
        if t.ndim == 0:
            return ref[i] + pd.Timedelta(days=float(t) * 365.25)
        return ref[i] + pd.to_timedelta(t * 365.25, unit="D")

    meas, cond, drug, proc, vis = [], [], [], [], []
    for i in range(n):
        nt = rng.poisson(p["tests_per_year"] * 6.5)
        t = np.sort(rng.uniform(-3, 3.5, nt)); t = t[t <= end_t[i]]
        eg = np.maximum(base[i] + slope[i] * t, 5) * np.exp(rng.normal(0, 0.06, len(t)))
        scr = _scr(eg, age[i], female[i]) * (88.4 if p["creat_unit"] == "umol/L" else 1)
        for tt, v in zip(t, scr):
            meas.append((ids[i], cid("creatinine"), date(i, tt), round(v, 3), p["creat_unit"]))
        egt = base[i] + slope[i] * t
        if len(t) and egt.min() < 10 and rng.random() < 0.7:
            proc.append((ids[i], S["dialysis_transplant_proc"]["concepts"][0], date(i, t[egt < 10][0] + 0.05)))
        for a, (mu, sd, unit, av) in LABS.items():
            if rng.random() > av:
                continue
            tl = rng.uniform(-3, min(3.5, end_t[i]), rng.poisson(10))
            for tt in tl:
                e = base[i] + slope[i] * tt
                shift = {"potassium": 0.01 * (60 - e), "bicarbonate": -0.05 * (60 - e), "hemoglobin": -0.03 * (60 - e)}.get(a, 0)
                v = rng.normal(mu + shift + (1.2 * dm[i] if a == "hba1c" else 0), sd)
                u = unit
                if p["g_per_l"] and a in ("albumin", "hemoglobin"):
                    v, u = v * 10, "g/L"
                meas.append((ids[i], cid(a), date(i, tt), round(v, 2), u))
        if rng.random() < p["uacr_frac"]:
            for tt in rng.uniform(-3, 3, rng.integers(2, 5)):
                v = uacr[i] / 8.84 if p["uacr_unit"] == "mg/mmol" else uacr[i]
                meas.append((ids[i], cid("uacr"), date(i, tt), round(v, 2), p["uacr_unit"]))
        for flag, name in [(dm[i], "diabetes"), (htn[i], "hypertension"), (hf[i], "heart_failure"), (cvd[i], "cardiovascular_disease")]:
            if flag and rng.random() < p["cond_rec"]:
                for tt in rng.uniform(-3, 3.5, rng.integers(4, 8)):
                    cond.append((ids[i], S[name]["concepts"][0], date(i, tt)))
        if rng.random() < 0.08:
            cond.append((ids[i], S["aki"]["concepts"][0], date(i, rng.uniform(-2, 2))))
        for name, pr in [("acei_arb", .6), ("sglt2", .15), ("diuretic", .4), ("nsaid", .2)]:
            if rng.random() < pr * p["drug_rec"]:
                for tt in rng.uniform(-3, 3.5, rng.integers(3, 6)):
                    drug.append((ids[i], rng.choice(S[name]["concepts"]), date(i, tt)))
        for tt in np.sort(rng.uniform(-3, min(3.5, end_t[i]), rng.poisson(8))):
            vis.append((ids[i], 9201 if rng.random() < 0.08 else 9202, date(i, tt)))

    mdf = pd.DataFrame(meas, columns=["person_id", "measurement_concept_id", "measurement_date", "value_as_number", "unit_source_value"])
    mdf.insert(0, "measurement_id", np.arange(1, len(mdf) + 1))
    person = pd.DataFrame(dict(person_id=ids, gender_concept_id=np.where(female, 8532, 8507),
                               year_of_birth=(ref.year - age), race_concept_id=rng.choice([8527, 8516, 8515, 0], n, p=[.6, .25, .08, .07]),
                               ethnicity_concept_id=rng.choice([38003563, 38003564], n, p=[.15, .85])))
    op = pd.DataFrame(dict(person_id=ids, observation_period_start_date=date(slice(None), -3.2),
                           observation_period_end_date=date(slice(None), np.where(np.isfinite(end_t), end_t, 3.6))))
    death = pd.DataFrame(dict(person_id=ids[np.isfinite(death_t)], death_date=date(np.isfinite(death_t), death_t[np.isfinite(death_t)])))
    mk = lambda rows, cols: pd.DataFrame(rows, columns=cols)
    return dict(person=person, observation_period=op, measurement=mdf,
                condition_occurrence=mk(cond, ["person_id", "condition_concept_id", "condition_start_date"]),
                drug_exposure=mk(drug, ["person_id", "drug_concept_id", "drug_exposure_start_date"]),
                procedure_occurrence=mk(proc, ["person_id", "procedure_concept_id", "procedure_date"]),
                visit_occurrence=mk(vis, ["person_id", "visit_concept_id", "visit_start_date"]), death=death)
