"""Study registry. A study = cohort builder + feature builder + a YAML config."""
from __future__ import annotations
from importlib import import_module

STUDIES = {"kidney": "rwe.studies.kidney", "cancer": "rwe.studies.cancer"}


def get_study(name: str):
    if name not in STUDIES:
        raise KeyError(f"Unknown study '{name}'. Available: {sorted(STUDIES)}")
    pkg = STUDIES[name]
    cohort = import_module(pkg + ".cohort")
    features = import_module(pkg + ".features")
    return cohort.build_cohort, features.build_features
