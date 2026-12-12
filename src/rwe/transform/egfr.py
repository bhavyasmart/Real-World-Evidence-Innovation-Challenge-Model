"""2021 race-free CKD-EPI creatinine equation (Inker et al., NEJM 2021)."""
from __future__ import annotations
import numpy as np


def ckd_epi_2021(scr_mg_dl, age_years, female) -> np.ndarray:
    scr = np.asarray(scr_mg_dl, dtype=float)
    age = np.asarray(age_years, dtype=float)
    f = np.asarray(female, dtype=bool)
    kappa = np.where(f, 0.7, 0.9)
    alpha = np.where(f, -0.241, -0.302)
    ratio = scr / kappa
    return (142.0 * np.minimum(ratio, 1.0) ** alpha * np.maximum(ratio, 1.0) ** -1.200
            * 0.9938 ** age * np.where(f, 1.012, 1.0))
