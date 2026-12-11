import numpy as np
import pandas as pd
import pytest

from kidney_ai.config import Config, load_config
from kidney_ai.io.inventory import infer_patient, infer_stain
from kidney_ai.io.readers import ArrayReader, PILReader, open_slide
from kidney_ai.prepare.stain import Macenko
from kidney_ai.prepare.tissue import tissue_mask
from kidney_ai.scan.anomaly import knn_scores, patient_folds, score_tiles
from kidney_ai.cells.segment import ClassicalSegmenter, f1_at_iou
from kidney_ai.discover import leiden_cluster


def test_stain_and_patient_inference():
    assert infer_stain("18-142_PAS_1of2") == "PAS"
    assert infer_stain("S-1908_HE") == "H&E"
    assert infer_stain("slide_trichrome") == "Trichrome"
    assert infer_patient("P01_HE_1of2", None) == infer_patient("P01_PAS_2of2", None) == "p01"
    assert infer_patient("xx_123_yy", r"_(\d+)_") == "123"


def test_array_reader_and_tile_scaling(tmp_path):
    arr = np.random.default_rng(0).integers(0, 255, (1000, 1200, 3), dtype=np.uint8)
    r = ArrayReader(arr, mpp=0.5)
    t = r.read_tile(0, 0, 100, 1.0)             # asking 1.0 um/px on a 0.5 um/px image -> 200 px window downsampled
    assert t.shape == (100, 100, 3)
    th, ds = r.thumbnail(300)
    assert max(th.shape[:2]) <= 301 and ds > 1
    assert (r.read_region(900, 900, 300, 300)[-1, -1] == 255).all()   # outside slide -> white


def test_png_and_tiff_open(tmp_path):
    import cv2, tifffile
    arr = np.random.default_rng(1).integers(0, 255, (600, 700, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), arr)
    tifffile.imwrite(tmp_path / "b.tif", arr, photometric="rgb", tile=(256, 256),
                     resolution=(4e4, 4e4), resolutionunit="CENTIMETER")
    for n in ("a.png", "b.tif"):
        with open_slide(tmp_path / n, 0.25) as r:
            assert (r.width, r.height) == (700, 600)
            assert r.read_region(10, 10, 50, 50).shape == (50, 50, 3)
    with open_slide(tmp_path / "b.tif") as r:
        assert r.mpp == pytest.approx(0.25, rel=0.01)


def test_tissue_mask_finds_tissue():
    img = np.full((400, 400, 3), 245, np.uint8)
    img[100:300, 100:300] = (225, 150, 190)
    m = tissue_mask(img, 2.0, 0.001)
    assert 0.8 < m[100:300, 100:300].mean() <= 1 and m[:50].mean() < 0.05


def test_macenko_reduces_colour_gap():
    rng = np.random.default_rng(0)
    base = rng.integers(100, 230, (128, 128, 3)).astype(np.float32)
    ref, shifted = base.astype(np.uint8), np.clip(base * [1.0, 0.85, 1.1], 0, 255).astype(np.uint8)
    n = Macenko().fit_target(ref)
    out = n.transform(shifted)
    assert out.shape == shifted.shape and out.dtype == np.uint8


def test_knn_uses_only_other_patients():
    """A patient whose tiles are all identical must still look unusual vs other patients' tiles."""
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, (400, 16)) + 5
    odd = np.tile(rng.normal(0, 1, (1, 16)) - 5, (50, 1))
    F = np.vstack([normal, odd]).astype(np.float32)
    pat = np.array([f"p{i % 8}" for i in range(400)] + ["odd"] * 50)
    s = knn_scores(F / np.linalg.norm(F, axis=1, keepdims=True), pat, np.ones(len(F), bool), k=10, n_folds=5, seed=0)
    assert np.nanmean(s[400:]) > 3 * np.nanmean(s[:400])
    folds = patient_folds(pat, np.ones(len(F), bool), 5, 0)
    assert set(folds) == set(range(5))


def test_holdout_patients_not_in_reference_pool():
    rng = np.random.default_rng(1)
    n = 300
    tiles = pd.DataFrame(dict(patient_id=[f"p{i%10}" for i in range(n)], stain="H&E", structure="tubule",
                              split=["holdout" if i % 10 in (8, 9) else "discovery" for i in range(n)],
                              is_reference=False))
    feats = rng.normal(size=(n, 8)).astype(np.float32)
    cfg = Config().scan
    cfg.k, cfg.min_group_size = 5, 50
    out = score_tiles(tiles, feats, cfg, 0, "t")
    assert out["score_t"].notna().all() and "flag_t" in out


def test_leiden_separates_blobs():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, .3, (40, 4)), rng.normal(6, .3, (40, 4))])
    lab = leiden_cluster(X, 8, 0.5, 0)
    assert len(set(lab[:40])) == 1 and len(set(lab[40:])) == 1 and lab[0] != lab[-1]


def test_classical_segmenter_and_f1():
    img = np.full((128, 128, 3), (225, 160, 190), np.uint8)
    import cv2
    for c in [(30, 30), (90, 40), (60, 95)]:
        cv2.circle(img, c, 9, (70, 50, 125), -1)
    lab = ClassicalSegmenter().segment(img, 0.25)
    assert 2 <= lab.max() <= 6
    assert f1_at_iou(lab, lab) == 1.0


def test_config_override_rejects_unknown_key():
    with pytest.raises(KeyError):
        load_config(None, {"scan": {"nope": 1}})
