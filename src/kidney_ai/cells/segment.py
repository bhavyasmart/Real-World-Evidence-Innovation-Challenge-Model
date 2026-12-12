"""Nucleus segmenters behind one interface: segment(rgb, mpp) -> int label image (0 = background)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import color, feature, filters, measure, morphology, segmentation


class ClassicalSegmenter:
    """Hematoxylin deconvolution + Otsu + distance-transform watershed. No weights, runs anywhere."""
    name = "classical"

    def segment(self, rgb: np.ndarray, mpp: float) -> np.ndarray:
        h = filters.gaussian(color.rgb2hed(rgb)[..., 0], 1.0)
        if h.std() < 1e-4:
            return np.zeros(rgb.shape[:2], np.int32)
        mask = h > filters.threshold_otsu(h)
        min_px = max(12, int(12.0 / mpp ** 2))
        mask = morphology.remove_small_objects(mask, min_px)
        mask = ndi.binary_fill_holes(morphology.binary_opening(mask, morphology.disk(1)))
        if not mask.any():
            return np.zeros(mask.shape, np.int32)
        dist = ndi.distance_transform_edt(mask)
        md = max(2, int(3.0 / mpp))
        pk = feature.peak_local_max(dist, min_distance=md, labels=measure.label(mask), exclude_border=False)
        markers = np.zeros(mask.shape, np.int32)
        markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
        return segmentation.watershed(-dist, markers, mask=mask).astype(np.int32)


class StarDistSegmenter:
    name = "stardist"

    def __init__(self):
        from stardist.models import StarDist2D
        self.model = StarDist2D.from_pretrained("2D_versatile_he")

    def segment(self, rgb, mpp):
        from csbdeep.utils import normalize
        lab, _ = self.model.predict_instances(normalize(rgb, 1, 99.8), scale=0.5 / mpp if mpp < 0.4 else 1.0)
        return lab.astype(np.int32)


class CellposeSegmenter:
    name = "cellpose"

    def __init__(self):
        from cellpose import models
        self.model = models.CellposeModel(gpu=True)

    def segment(self, rgb, mpp):
        out = self.model.eval(rgb, diameter=8.0 / mpp)[0]
        return np.asarray(out).astype(np.int32)


def load_segmenter(name: str):
    return {"classical": ClassicalSegmenter, "stardist": StarDistSegmenter, "cellpose": CellposeSegmenter}[name]()


def f1_at_iou(pred: np.ndarray, truth: np.ndarray, iou: float = 0.5) -> float:
    """Instance F1 for model selection against pathologist-checked masks."""
    p_ids, t_ids = [i for i in np.unique(pred) if i], [i for i in np.unique(truth) if i]
    if not p_ids and not t_ids:
        return 1.0
    matched, used = 0, set()
    for t in t_ids:
        tm = truth == t
        best, bj = 0.0, None
        for p in np.unique(pred[tm]):
            if p == 0 or p in used:
                continue
            pm = pred == p
            j = (tm & pm).sum() / max((tm | pm).sum(), 1)
            if j > best:
                best, bj = j, p
        if best >= iou:
            matched += 1
            used.add(bj)
    tp, fp, fn = matched, len(p_ids) - matched, len(t_ids) - matched
    return 2 * tp / max(2 * tp + fp + fn, 1)


def benchmark(segmenters: list, tiles: list, truths: list, mpp: float) -> dict:
    return {s.name: float(np.mean([f1_at_iou(s.segment(t, mpp), g) for t, g in zip(tiles, truths)]))
            for s in segmenters}
