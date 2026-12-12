import pandas as pd
import pytest
from rwe import pipeline as P
from rwe.sim.site_shift import add_simulated_sites, DEFAULT_SHIFTS


def test_all_sites_ingested_without_errors(built):
    assert len(built["reps"]) == 4 and all(not r["errors"] for r in built["reps"])
    assert len({f for r in built["reps"] for f in r["formats_inside"]}) >= 3          # several file formats exercised


def test_person_ids_unique_across_sites(built):
    t = P.load_staging(built["cfg"])
    assert t["person"]["person_id"].is_unique


def test_cohort_sane(built):
    c = built["res"]["cohort"]
    assert len(c) > 50 and c["outcome"].isin([0, 1]).all()
    assert 0.02 < c.loc[c["in_primary"], "outcome"].mean() < 0.9
    assert (c.loc[c["lost_to_followup"] == 1, "outcome"] == 0).all()
    assert c["person_id"].is_unique and c["site_id"].nunique() == 4


def test_model_table_has_no_outcome_derived_columns(built):
    cols = set(built["res"]["model_table"].columns)
    assert not cols & {"outcome_date", "outcome_type", "competing_death", "lost_to_followup", "followup_signal", "followup_egfr_n"}


def test_audit_and_splits_written(built):
    meta = built["res"]["split_meta"]
    assert len(meta["folds"]) == 4 and set(built["res"]["final_features"])
    assert (P.out_dirs(built["cfg"])[0] / "final_features.json").exists()


def test_features_do_not_use_future_information(built):
    """Delete every record dated AFTER each patient's index date: features must not change."""
    cfg, res = built["cfg"], built["res"]
    tables = P.load_staging(cfg)
    _, build_features = __import__("rwe.studies", fromlist=["get_study"]).get_study(cfg.study_name)
    idx = res["cohort"][["person_id", "index_date"]]
    cut = {}
    for t, dcol in [("measurement", "measurement_date"), ("condition_occurrence", "condition_start_date"),
                    ("drug_exposure", "drug_exposure_start_date"), ("visit_occurrence", "visit_start_date"),
                    ("procedure_occurrence", "procedure_date")]:
        if t in tables:
            m = tables[t].merge(idx, on="person_id", how="left")
            cut[t] = tables[t][~(m[dcol] > m["index_date"]).fillna(False).values].reset_index(drop=True)
    t2 = {**tables, **cut}
    a = build_features(tables, res["cohort"], cfg, cfg.study)[0]
    b = build_features(t2, res["cohort"], cfg, cfg.study)[0]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False)


def test_simulation_is_separate_and_labelled(built):
    out = P.simulate(built["cfg"])
    assert all("__sim_" in s for s in out["simulated_sites"])
    assert (P.out_dirs(built["cfg"])[1] / "SIMULATION_LABEL_simulated.json").exists()
    real = pd.read_parquet(P.out_dirs(built["cfg"])[0] / "cohort.parquet")
    assert not real["site_id"].str.contains("__sim_").any()


def test_manifest(built):
    man = P.write_manifest(built["cfg"], built["reps"], built["res"])
    assert man["config_sha256"] and all(i["sha256"] for i in man["inputs"])
