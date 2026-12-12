import numpy as np, pandas as pd
from rwe.transform.egfr import ckd_epi_2021
from rwe.transform.units import harmonise_measurements, norm_unit
from rwe.config import Config


def test_ckd_epi_2021_reference_value():
    assert abs(ckd_epi_2021(1.0, 60, False) - 86.2) < 0.5


def test_ckd_epi_female_reference_value():
    assert abs(ckd_epi_2021(1.0, 60, True) - 64.5) < 0.5          # same Scr -> lower eGFR in women


def test_unit_normalisation():
    assert norm_unit(" µmol/L ") == "umol/l"
    assert norm_unit(None) is None


def test_harmonise_converts_rescues_and_removes_implausible():
    an = Config().measurements["analytes"]
    m = pd.DataFrame({
        "measurement_concept_id": pd.array([3016723, 3016723, 0, 3016723, 3023103], dtype="Int64"),
        "measurement_source_value": [None, None, "serum creatinine", None, None],
        "value_as_number": [88.4, 1.0, 1.2, 500.0, 4.2],
        "unit_source_value": ["umol/L", "mg/dL", "mg/dL", "mg/dL", "mmol/L"]})
    out, rep = harmonise_measurements(m, an)
    assert np.allclose(out.loc[0, "value_as_number"], 1.0, atol=0.01)       # umol/L -> mg/dL
    assert out.loc[2, "analyte"] == "creatinine"                            # rescued by alias
    assert np.isnan(out.loc[3, "value_as_number"])                          # 500 mg/dL implausible
    assert rep["analytes"]["creatinine"]["implausible_removed"] == 1
