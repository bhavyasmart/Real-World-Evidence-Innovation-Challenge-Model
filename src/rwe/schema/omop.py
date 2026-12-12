"""Minimal OMOP CDM table specs: column kinds, required columns, primary keys."""
from __future__ import annotations

OMOP_TABLES: dict[str, dict] = {
    "person": dict(
        cols=dict(person_id="int", gender_concept_id="int", year_of_birth="int", month_of_birth="int",
                  day_of_birth="int", birth_datetime="date", race_concept_id="int",
                  ethnicity_concept_id="int", person_source_value="str"),
        required=["person_id", "gender_concept_id", "year_of_birth"], pk=["person_id"]),
    "observation_period": dict(
        cols=dict(observation_period_id="int", person_id="int", observation_period_start_date="date",
                  observation_period_end_date="date"),
        required=["person_id", "observation_period_start_date", "observation_period_end_date"], pk=[]),
    "visit_occurrence": dict(
        cols=dict(visit_occurrence_id="int", person_id="int", visit_concept_id="int",
                  visit_start_date="date", visit_end_date="date"),
        required=["person_id", "visit_concept_id", "visit_start_date"], pk=[]),
    "condition_occurrence": dict(
        cols=dict(condition_occurrence_id="int", person_id="int", condition_concept_id="int",
                  condition_start_date="date", condition_source_value="str"),
        required=["person_id", "condition_concept_id", "condition_start_date"], pk=[]),
    "drug_exposure": dict(
        cols=dict(drug_exposure_id="int", person_id="int", drug_concept_id="int",
                  drug_exposure_start_date="date", drug_source_value="str"),
        required=["person_id", "drug_concept_id", "drug_exposure_start_date"], pk=[]),
    "measurement": dict(
        cols=dict(measurement_id="int", person_id="int", measurement_concept_id="int",
                  measurement_date="date", value_as_number="float", unit_concept_id="int",
                  unit_source_value="str", measurement_source_value="str", value_source_value="str"),
        required=["person_id", "measurement_date"], pk=[]),
    "observation": dict(
        cols=dict(observation_id="int", person_id="int", observation_concept_id="int",
                  observation_date="date", value_as_number="float"),
        required=["person_id", "observation_concept_id", "observation_date"], pk=[]),
    "procedure_occurrence": dict(
        cols=dict(procedure_occurrence_id="int", person_id="int", procedure_concept_id="int",
                  procedure_date="date"),
        required=["person_id", "procedure_concept_id", "procedure_date"], pk=[]),
    "death": dict(
        cols=dict(person_id="int", death_date="date"),
        required=["person_id", "death_date"], pk=["person_id"]),
    "concept_ancestor": dict(
        cols=dict(ancestor_concept_id="int", descendant_concept_id="int"),
        required=["ancestor_concept_id", "descendant_concept_id"], pk=[]),
}

# every table carrying a person_id (these get namespaced and referential-checked)
PERSON_TABLES = [t for t, s in OMOP_TABLES.items() if "person_id" in s["cols"]]
EVENT_TABLES = [t for t in PERSON_TABLES if t != "person"]
