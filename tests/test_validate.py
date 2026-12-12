import pandas as pd, pytest
from rwe.validate.checks import coerce_table, check_referential, SchemaError


def test_bad_rows_go_to_rejects_with_reason():
    df = pd.DataFrame({"person_id": ["1", "x", "3", "3"], "gender_concept_id": ["8507"] * 4,
                       "year_of_birth": ["1950", "1960", "1970", "1970"]})
    clean, rej, rep = coerce_table("person", df)
    assert list(clean["person_id"]) == [1, 3] and len(rej) == 1 and rep["duplicate_keys_dropped"] == 1


def test_dates_out_of_range_rejected():
    df = pd.DataFrame({"person_id": ["1", "1"], "measurement_date": ["2020-01-01", "1850-01-01"]})
    clean, rej, _ = coerce_table("measurement", df)
    assert len(clean) == 1 and "date_out_of_range" in rej["_reject_reason"].iloc[0]


def test_missing_required_column_raises():
    with pytest.raises(SchemaError):
        coerce_table("person", pd.DataFrame({"person_id": [1]}))


def test_orphans_dropped():
    t = {"person": pd.DataFrame({"person_id": pd.array([1], dtype="Int64")}),
         "measurement": pd.DataFrame({"person_id": pd.array([1, 2], dtype="Int64")})}
    t, rej, rep = check_referential(t)
    assert len(t["measurement"]) == 1 and rep["orphans_dropped"]["measurement"] == 1


def test_empty_table_is_accepted():
    clean, rej, rep = coerce_table("death", pd.DataFrame())
    assert len(clean) == 0 and rep["rows_in"] == 0
