"""Train-only feature selection, preprocessing and aggregate validation."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedShuffleSplit

KEYS = ["person_id", "site_id"]
FORBIDDEN = set(KEYS + ["index_date", "outcome", "in_primary", "outcome_date", "outcome_type",
                       "lost_to_followup", "competing_death", "followup_signal", "followup_egfr_n"])

def dump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False))

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read(path):
    return pd.read_csv(path) if str(path).endswith(".csv") else pd.read_parquet(path)

def verify_keys(df):
    if df[KEYS].isna().any().any() or df.person_id.duplicated().any():
        raise ValueError("Require unique, nonmissing globally namespaced person IDs and site IDs")
    if df.site_id.astype(str).str.contains("__sim_", regex=False).any():
        raise ValueError("Simulated copies must not be mixed with original patients")

def primary(df):
    verify_keys(df)
    if not df.in_primary.isin([True, False, 0, 1]).all():
        raise ValueError("Invalid primary-cohort flag")
    df = df.loc[df.in_primary == True].reset_index(drop=True)
    if not df.outcome.isin([0, 1]).all():
        raise ValueError("Outcome must be 0/1 on eligible rows")
    return df

def load_development(folder):
    folder = Path(folder)
    cols = KEYS + ["index_date", "outcome", "in_primary"]
    f, c = read(folder / "features.parquet"), read(folder / "cohort.parquet")[cols]
    verify_keys(f); verify_keys(c)
    out = c.merge(f, on=KEYS, validate="one_to_one")
    if len(out) != len(c) or len(out) != len(f):
        raise ValueError("Cohort and features have mismatched patients")
    return out

def split_calibration(df, fraction, seed):
    if df.outcome.nunique() != 2 or df.outcome.value_counts().min() < 4:
        raise ValueError("Need at least four patients in each outcome class for fitting/calibration")
    n = max(2, int(np.ceil(len(df)*fraction)))
    a, b = next(StratifiedShuffleSplit(n_splits=1, test_size=n, random_state=seed).split(df, df.outcome))
    fit, cal = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
    if fit.outcome.nunique() != 2 or cal.outcome.nunique() != 2:
        raise ValueError("Both training and calibration partitions require both classes")
    return fit, cal

def numeric(df, name):
    v = pd.to_numeric(df[name], errors="raise").astype(float).to_numpy()
    return np.where(np.isfinite(v), v, np.nan)

def fit_preprocessor(df, registry, min_availability=.4, majority=.5):
    selected = []
    seen = set()
    for spec in registry:
        name = spec["name"]
        if name in FORBIDDEN or name in seen or name.endswith("_missing"):
            raise ValueError(f"Prohibited or duplicate registry feature: {name}")
        seen.add(name)
        v = numeric(df, name)
        passes = []
        for _, idx in df.groupby("site_id").indices.items():
            x = v[idx]
            passes.append(np.isfinite(x).mean() >= min_availability if spec["kind"] == "continuous"
                          else bool(np.any(x > 0)))
        if not (spec.get("core") or np.mean(passes) > majority) or not np.isfinite(v).any():
            continue
        med = float(np.nanmedian(v))
        filled = np.where(np.isfinite(v), v, med)
        sd = max(float(filled.std()), 1e-6)
        selected.append({"name": name, "median": med, "mean": float(filled.mean()), "scale": sd})
    if not selected:
        raise ValueError("No eligible training features")
    return selected

def transform(df, prep):
    result = []
    for f in prep:
        v = numeric(df, f["name"])
        missing = ~np.isfinite(v)
        result.extend([np.clip((np.where(missing, f["median"], v) - f["mean"]) / f["scale"], -10, 10), missing])
    return np.column_stack(result).astype(np.float32)

def fit_logistic(x, y):
    m = LogisticRegression(C=1., max_iter=2000, solver="lbfgs").fit(x, y)
    return {"coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0])}

def linear(x, model):
    return x @ np.asarray(model["coef"]) + model["intercept"]

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))

def calibrate(z, y):
    m = LogisticRegression(C=1., max_iter=1000).fit(np.asarray(z).reshape(-1, 1), y)
    return {"slope": float(m.coef_[0, 0]), "intercept": float(m.intercept_[0])}

def probability(z, cal):
    return sigmoid(cal["slope"] * z + cal["intercept"])

def metrics(y, p, threshold=.5, min_n=20):
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    if n < min_n or min(int(y.sum()), int(n-y.sum())) < 5:
        return {"n": n, "status": "insufficient sample/events"}
    pred = p >= threshold
    z = np.log(np.clip(p, 1e-6, 1-1e-6) / (1-np.clip(p, 1e-6, 1-1e-6)))
    cal = LogisticRegression(C=1e6, max_iter=2000).fit(z.reshape(-1,1), y)
    bins = np.minimum((p*10).astype(int), 9)
    ece = sum(float((bins==i).mean())*abs(float(p[bins==i].mean()-y[bins==i].mean())) for i in range(10) if np.any(bins==i))
    return dict(n=n, events=int(y.sum()), prevalence=float(y.mean()), auroc=float(roc_auc_score(y,p)),
                auprc=float(average_precision_score(y,p)), brier=float(brier_score_loss(y,p)),
                log_loss=float(log_loss(y,p,labels=[0,1])), ece_10=ece,
                calibration_intercept=float(cal.intercept_[0]), calibration_slope=float(cal.coef_[0,0]),
                sensitivity=float(pred[y==1].mean()), specificity=float((~pred[y==0]).mean()),
                ppv=float(y[pred].mean()) if pred.any() else None, threshold=threshold)
