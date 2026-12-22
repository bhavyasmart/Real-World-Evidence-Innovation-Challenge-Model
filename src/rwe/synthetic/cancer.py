"""Synthetic OMOP-style breast-cancer data (systemic therapy start + 30-day acute care).
Site differences: acute-care capture, lab availability, loss to follow-up, lab units. NOT clinically valid."""
from __future__ import annotations
import numpy as np
import pandas as pd

BASE = pd.Timestamp("2018-01-01")
DEFAULT_SITES = {
    "site_a": dict(visit_capture=0.95, lab_av=0.9, loss_frac=0.05, anc_unit="10*3/uL", bili_unit="mg/dL", cond_rec=0.9),
    "site_b": dict(visit_capture=0.60, lab_av=0.7, loss_frac=0.20, anc_unit="/uL", bili_unit="umol/L", cond_rec=0.8),
    "site_c": dict(visit_capture=0.85, lab_av=0.5, loss_frac=0.10, anc_unit="10^9/L", bili_unit="mg/dL", cond_rec=0.6),
    "site_d": dict(visit_capture=0.75, lab_av=0.8, loss_frac=0.30, anc_unit="K/uL", bili_unit="mg/dL", cond_rec=0.9),
}
LABS = {"hemoglobin": (12.0, 1.5, "g/dL"), "albumin": (4.0, 0.4, "g/dL"), "creatinine": (0.9, 0.25, "mg/dL"),
        "alt": (28, 14, "U/L"), "bilirubin": (0.6, 0.25, "mg/dL"), "anc": (4.5, 1.8, "10*3/uL"),
        "platelets": (250, 70, "10*3/uL"), "wbc": (7, 2.5, "10*3/uL")}


def generate_site(site_id, n, seed, p, csets, mcfg) -> dict:
    rng = np.random.default_rng(seed)
    S = csets["sets"]; cid = lambda a: mcfg["analytes"][a]["concept_ids"][0]
    ids = np.arange(1, n + 1)
    age = rng.integers(p.get("age_min",30), p.get("age_max",86), n); female = rng.random(n) < 0.99
    ref = BASE + pd.to_timedelta(rng.integers(0, 1800, n), unit="D")
    D = lambda i, days: ref[i] + pd.Timedelta(days=float(days))
    met = rng.random(n) < 0.25
    classes = ["chemo", "endocrine", "her2_targeted", "cdk46_inhibitor", "immunotherapy"]
    reg = {c: np.zeros(n, bool) for c in classes}
    pick = rng.choice(classes, n, p=[.5, .3, .1, .05, .05])
    for i, c in enumerate(pick):
        reg[c][i] = True
    reg["her2_targeted"] |= (rng.random(n) < 0.08) & reg["chemo"]
    cond, drug, vis, meas = [], [], [], []
    outcome = np.zeros(n, bool)
    end_days = np.where(rng.random(n) < p["loss_frac"], rng.uniform(5, 29, n), 120.0)
    death_day = np.where(rng.random(n) < 0.01, rng.uniform(3, 30, n), np.inf)
    end_days = np.minimum(end_days, death_day)
    for i in range(n):
        dm, htn, hf, copd = rng.random(4) < [0.2, 0.4, 0.06, 0.08]
        for flag, name in [(met[i], "metastatic_disease"), (dm, "diabetes"), (htn, "hypertension"), (hf, "heart_failure"), (copd, "copd")]:
            if flag and rng.random() < p["cond_rec"]:
                cond.append((ids[i], S[name]["concepts"][0], D(i, -rng.uniform(5, 300))))
        cond.append((ids[i], S["breast_cancer"]["concepts"][0], D(i, -rng.uniform(10, 400))))
        for name, pr in [("opioid", .3 + .2 * met[i]), ("corticosteroid", .3), ("anticoagulant", .1)]:
            if rng.random() < pr:
                drug.append((ids[i], rng.choice(S[name]["concepts"]), D(i, -rng.uniform(3, 300))))
        for c in classes:
            if reg[c][i]:
                for k in range(3):                                   # cycles at day 0, 21, 42
                    if 21 * k > end_days[i]:
                        break
                    drug.append((ids[i], rng.choice(S[c]["concepts"]), D(i, 21 * k)))
        n_prior = rng.poisson(0.3 + 0.8 * met[i])
        for _ in range(n_prior):
            if rng.random() < p["visit_capture"]:
                vis.append((ids[i], 9203 if rng.random() < .8 else 9201, D(i, -rng.uniform(2, 360))))
        alb = rng.normal(4.0 - 0.4 * met[i], 0.4); hb = rng.normal(12 - 1.0 * met[i], 1.5)
        vals = {"hemoglobin": hb, "albumin": alb}
        for a, (mu, sd, unit) in LABS.items():
            if rng.random() > p["lab_av"]:
                continue
            v = vals.get(a, max(rng.normal(mu, sd), 0.05))
            u = unit
            if a == "anc" and p["anc_unit"] == "/uL":
                v, u = v * 1000, "/uL"
            elif a == "anc":
                u = p["anc_unit"]
            if a == "bilirubin" and p["bili_unit"] == "umol/L":
                v, u = v / 0.05848, "umol/L"
            meas.append((ids[i], cid(a), D(i, -rng.uniform(1, 60)), round(float(v), 2), u))
        logit = (-2.2 + p.get("risk_offset",0.) + 0.03 * (age[i] - 60) + 0.7 * reg["chemo"][i] + 0.5 * reg["her2_targeted"][i] + 0.6 * reg["cdk46_inhibitor"][i]
                 + 0.9 * met[i] + 0.5 * min(n_prior, 3) + 0.5 * (alb < 3.5) + 0.4 * (hb < 10))
        outcome[i] = rng.random() < 1 / (1 + np.exp(-logit))
        if outcome[i]:
            day = rng.integers(1, 31)
            if day <= end_days[i] and rng.random() < p["visit_capture"]:
                vis.append((ids[i], 9203 if rng.random() < .7 else 9201, D(i, day)))
        for d in (35, 70):
            vis.append((ids[i], 9202, D(i, d))) if d <= end_days[i] + 10 else None
        vis.append((ids[i], 9202, D(i, -30)))
    person = pd.DataFrame(dict(person_id=ids, gender_concept_id=np.where(female, 8532, 8507), year_of_birth=(ref.year - age),
                               race_concept_id=rng.choice([8527, 8516, 8515, 0], n, p=[.6, .2, .12, .08]),
                               ethnicity_concept_id=rng.choice([38003563, 38003564], n, p=[.15, .85])))
    op = pd.DataFrame(dict(person_id=ids, observation_period_start_date=[D(i, -rng.uniform(150, 700)) for i in range(n)],
                           observation_period_end_date=[D(i, e if e < 120 else 120.0 + 10) for i, e in enumerate(end_days)]))
    fin = np.isfinite(death_day)
    death = pd.DataFrame(dict(person_id=ids[fin], death_date=[D(i, d) for i, d in zip(np.where(fin)[0], death_day[fin])]))
    mk = lambda rows, cols: pd.DataFrame(rows, columns=cols)
    mdf = mk(meas, ["person_id", "measurement_concept_id", "measurement_date", "value_as_number", "unit_source_value"])
    mdf.insert(0, "measurement_id", np.arange(1, len(mdf) + 1))
    return dict(person=person, observation_period=op, measurement=mdf,
                condition_occurrence=mk(cond, ["person_id", "condition_concept_id", "condition_start_date"]),
                drug_exposure=mk(drug, ["person_id", "drug_concept_id", "drug_exposure_start_date"]),
                visit_occurrence=mk(vis, ["person_id", "visit_concept_id", "visit_start_date"]), death=death)
