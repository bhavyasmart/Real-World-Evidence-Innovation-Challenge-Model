"""Whole pipeline on a small synthetic set (no GPU, no weights). Takes a couple of minutes on one CPU."""
import pandas as pd
import pytest

from kidney_ai.config import load_config
from kidney_ai.pipeline import Pipeline
from kidney_ai.synthetic import make_dataset


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    make_dataset(root / "in", 9)
    cfg = load_config(None, dict(
        runtime=dict(workers=2), data=dict(holdout_frac=0.25, reference_column="clin_diagnosis"),
        features=dict(backbones=["debug", "debug2"], batch_size=64),
        scan=dict(k=15, n_folds=4, min_group_size=80, flag_quantile=0.97, iforest_max_fit=3000),
        cells=dict(max_tiles_per_area=3, normal_patients=9, normal_tiles_per_patient=3),
        discover=dict(min_patients=2, pca_dim=6, knn=6, agree_jaccard=0.2),
        validate=dict(stability_runs=4, stability_min_pass=2, min_holdout_patients=2)))
    Pipeline(cfg, root / "in", root / "out").run()
    return root / "out", cfg


def test_outputs_exist(run):
    out, _ = run
    for f in ["inventory.parquet", "split.json", "scan/tiles_scored.parquet", "scan/areas.parquet", "normal/reference.parquet",
              "validate/patterns_validated.parquet", "report/patterns.csv", "report/image_list.csv", "report/summary.json",
              "report/gallery/index.html"]:
        assert (out / f).exists(), f
    assert len(list((out / "report" / "heatmaps").glob("*.png"))) >= 5


def test_resume_is_cheap_and_deterministic(run):
    out, cfg = run
    before = pd.read_parquet(out / "scan" / "areas.parquet")
    Pipeline(cfg, out.parent / "in", out).run(["scan"])            # re-run one stage alone
    after = pd.read_parquet(out / "scan" / "areas.parquet")
    pd.testing.assert_frame_equal(before, after)


def test_holdout_never_in_discovery_clustering(run):
    out, _ = run
    a = pd.read_parquet(out / "discover" / "areas_patterns.parquet")
    assert (a.loc[a.split == "holdout", "pattern"] == -1).all()


def test_every_pattern_has_a_verdict(run):
    out, _ = run
    vp = pd.read_parquet(out / "validate" / "patterns_validated.parquet")
    assert set(vp.status) <= {"candidate", "weak", "drop"}
    assert "batch_auc" in vp and "holdout_ok" in vp


def test_input_with_a_broken_file_does_not_crash(tmp_path):
    make_dataset(tmp_path / "in", 5)
    (tmp_path / "in" / "broken.svs").write_bytes(b"not an image")
    cfg = load_config(None, dict(features=dict(backbones=["debug"])))
    Pipeline(cfg, tmp_path / "in", tmp_path / "out").run(["inventory"])
    bad = pd.read_csv(tmp_path / "out" / "unreadable_files.csv")
    assert "broken.svs" in bad.path.iloc[0]
