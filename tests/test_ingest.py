import json, sqlite3, zipfile
import pandas as pd
import pytest
from rwe.ingest import ingest_source
from rwe.ingest.readers import read_any, detect_format
from rwe.config import Config

PERSON = pd.DataFrame({"person_id": [1, 2], "gender_concept_id": [8507, 8532], "year_of_birth": [1950, 1960]})


@pytest.mark.parametrize("fmt", ["csv", "tsv", "csv.gz", "parquet", "json", "jsonl", "xlsx", "sqlite", "zip", "semicolon"])
def test_every_format_reads_to_person(tmp_path, fmt):
    p = tmp_path / ("person." + fmt if fmt != "semicolon" else "person.csv")
    if fmt == "csv": PERSON.to_csv(p, index=False)
    elif fmt == "tsv": PERSON.to_csv(p, index=False, sep="\t")
    elif fmt == "csv.gz": PERSON.to_csv(p, index=False)
    elif fmt == "parquet": PERSON.to_parquet(p)
    elif fmt == "json": p.write_text(PERSON.to_json(orient="records"))
    elif fmt == "jsonl": PERSON.to_json(p, orient="records", lines=True)
    elif fmt == "xlsx": PERSON.to_excel(p, index=False)
    elif fmt == "sqlite":
        con = sqlite3.connect(p); PERSON.to_sql("person", con, index=False); con.close()
    elif fmt == "zip":
        with zipfile.ZipFile(p, "w") as z: z.writestr("person.csv", PERSON.to_csv(index=False))
    elif fmt == "semicolon": PERSON.to_csv(p, index=False, sep=";")
    tables, rep = ingest_source(p)
    assert "person" in tables and len(tables["person"]) == 2


def test_partitioned_files_are_concatenated(tmp_path):
    for i in (1, 2):
        PERSON.to_csv(tmp_path / f"person_000{i}.csv", index=False)
    assert len(read_any(tmp_path)["person"]) == 4


def test_unknown_table_reported_not_fatal(tmp_path):
    pd.DataFrame({"foo": [1]}).to_csv(tmp_path / "mystery.csv", index=False)
    PERSON.to_csv(tmp_path / "person.csv", index=False)
    tables, rep = ingest_source(tmp_path)
    assert rep["unmapped_tables"][0]["name"] == "mystery" and "person" in tables


def test_column_and_value_map_for_non_omop_files(tmp_path):
    pd.DataFrame({"pt": [1], "sex": ["Female"], "yob": [1955]}).to_csv(tmp_path / "patients.csv", index=False)
    tables, _ = ingest_source(tmp_path, table_map={"patients": "person"},
                              column_map={"person": {"pt": "person_id", "sex": "gender_concept_id", "yob": "year_of_birth"}},
                              value_map={"person": {"gender_concept_id": {"Female": 8532}}})
    assert tables["person"].loc[0, "gender_concept_id"] == 8532


def test_zip_path_traversal_rejected(tmp_path):
    p = tmp_path / "evil.zip"
    with zipfile.ZipFile(p, "w") as z: z.writestr("../escape.csv", "a\n1")
    with pytest.raises(ValueError):
        read_any(p)


def test_fhir_bundle_maps_to_omop(tmp_path):
    bundle = {"resourceType": "Bundle", "entry": [
        {"resource": {"resourceType": "Patient", "id": "p1", "gender": "female", "birthDate": "1960-03-02"}},
        {"resource": {"resourceType": "Observation", "subject": {"reference": "Patient/p1"},
                      "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0"}]},
                      "effectiveDateTime": "2024-01-05T10:00:00Z", "valueQuantity": {"value": 1.4, "unit": "mg/dL"}}},
        {"resource": {"resourceType": "Condition", "subject": {"reference": "Patient/p1"},
                      "code": {"coding": [{"system": "http://snomed.info/sct", "code": "73211009"}]}, "onsetDateTime": "2023-02-01"}}]}
    (tmp_path / "x.json").write_text(json.dumps(bundle))
    assert detect_format(tmp_path / "x.json") == "json"
    tables, rep = ingest_source(tmp_path / "x.json", Config().crosswalk)
    assert tables["measurement"].loc[0, "measurement_concept_id"] == 3016723
    assert tables["person"].loc[0, "gender_concept_id"] == 8532
    assert tables["condition_occurrence"].loc[0, "condition_concept_id"] == 201820
