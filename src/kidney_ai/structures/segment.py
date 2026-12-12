"""Stage D0: map kidney structures (1 glomerulus, 2 tubule, 3 vessel, 4 interstitium, 0 background).

'heuristic' is a classical bootstrap (nuclear density + lumen shape) so the pipeline runs end to end
without labels; replace it by the trained U-Net (training/unet.py) as soon as pathologist masks exist.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import color, filters, measure, morphology

from ..config import Config
from ..io.readers import SlideReader
from ..prepare.tissue import tissue_mask
from ..utils import save_npz


class StructureMap:
    """Label raster at `mpp_map` micrometres per pixel plus helpers to look up level-0 boxes."""

    def __init__(self, labels: np.ndarray, mpp_map: float, mpp_l0: float, n_classes: int = 5):
        self.labels, self.mpp_map, self.mpp_l0, self.n = labels.astype(np.uint8), mpp_map, mpp_l0, n_classes
        self.scale = mpp_l0 / mpp_map                     # level-0 px -> map px
        self._ii = [None] * n_classes

    def _integral(self, c):
        if self._ii[c] is None:
            self._ii[c] = cv2.integral((self.labels == c).astype(np.uint8))
        return self._ii[c]

    def fractions(self, x, y, size_l0) -> np.ndarray:
        """[n_tiles, n_classes] class fractions inside level-0 boxes."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        H, W = self.labels.shape
        x0 = np.clip(np.floor(x * self.scale).astype(int), 0, W); x1 = np.clip(np.ceil((x + size_l0) * self.scale).astype(int), 0, W)
        y0 = np.clip(np.floor(y * self.scale).astype(int), 0, H); y1 = np.clip(np.ceil((y + size_l0) * self.scale).astype(int), 0, H)
        area = np.maximum((x1 - x0) * (y1 - y0), 1)
        out = np.zeros((len(x), self.n))
        for c in range(self.n):
            ii = self._integral(c)
            out[:, c] = (ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]) / area
        return out

    def lookup(self, x, y) -> np.ndarray:
        H, W = self.labels.shape
        xi = np.clip((np.asarray(x) * self.scale).astype(int), 0, W - 1)
        yi = np.clip((np.asarray(y) * self.scale).astype(int), 0, H - 1)
        return self.labels[yi, xi]

    def save(self, path):
        save_npz(path, labels=self.labels, mpp_map=self.mpp_map, mpp_l0=self.mpp_l0)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["labels"], float(d["mpp_map"]), float(d["mpp_l0"]))


def _map_geometry(reader: SlideReader, mpp: float, cfg: Config):
    mpp_map = max(cfg.structures.target_mpp, max(reader.width, reader.height) * mpp / cfg.structures.max_map_dim)
    W, H = int(reader.width * mpp / mpp_map), int(reader.height * mpp / mpp_map)
    return mpp_map, W, H


def heuristic_structures(reader: SlideReader, mpp: float, cfg: Config) -> StructureMap:
    mpp_map, W, H = _map_geometry(reader, mpp, cfg)
    thumb, _ = reader.thumbnail(max(W, H))
    thumb = cv2.resize(thumb, (W, H), interpolation=cv2.INTER_AREA)
    tissue = tissue_mask(thumb, mpp_map, cfg.prepare.min_object_mm2)
    um = lambda v: max(1, int(round(v / mpp_map)))
    hed = color.rgb2hed(thumb)[..., 0]
    nuc = (hed > filters.threshold_otsu(hed[tissue])) if tissue.sum() > 100 else np.zeros_like(tissue)
    density = ndi.gaussian_filter(nuc.astype(np.float32), um(15))
    labels = np.zeros((H, W), np.uint8)
    labels[tissue] = 4
    # glomeruli: compact, nucleus-dense blobs 80-300 um across
    if tissue.sum() > 100:
        hi = density > (density[tissue].mean() + 1.5 * density[tissue].std())
        hi = morphology.binary_opening(hi & tissue, morphology.disk(um(10)))
        for r in measure.regionprops(measure.label(hi)):
            d = r.equivalent_diameter * mpp_map
            if 80 <= d <= 300 and r.solidity > 0.8:
                labels[measure.label(hi) == r.label] = 1
    # lumens: white holes enclosed by tissue
    filled = ndi.binary_fill_holes(morphology.binary_closing(tissue, morphology.disk(um(4))))
    lumen = filled & ~tissue
    lab = measure.label(lumen)
    for r in measure.regionprops(lab):
        d = r.equivalent_diameter * mpp_map
        if 10 <= d < 80:
            ring = morphology.binary_dilation(lab == r.label, morphology.disk(um(20))) & tissue & (labels != 1)
            labels[ring] = 2
        elif d >= 80:
            ring = morphology.binary_dilation(lab == r.label, morphology.disk(um(8))) & tissue & (labels != 1)
            labels[ring] = 3
    return StructureMap(labels, mpp_map, mpp)


def unet_structures(reader: SlideReader, mpp: float, cfg: Config) -> StructureMap:
    import torch
    from ..training.unet import load_unet
    model, device = load_unet(cfg.structures.checkpoint)
    mpp_map, W, H = _map_geometry(reader, mpp, cfg)
    win, ov = cfg.structures.window, cfg.structures.overlap
    step = win - ov
    probs = np.zeros((model.n_classes, H, W), np.float16)
    f0 = win * mpp_map / mpp                                     # window footprint in level-0 px
    with torch.inference_mode():
        for y in range(0, H, step):
            for x in range(0, W, step):
                tile = reader.read_tile(int(x * mpp_map / mpp), int(y * mpp_map / mpp), win, mpp_map)
                t = torch.from_numpy(tile).permute(2, 0, 1)[None].float().div(255).to(device)
                p = torch.softmax(model(t), 1)[0].cpu().numpy()
                h, w = min(win, H - y), min(win, W - x)
                probs[:, y:y + h, x:x + w] = np.maximum(probs[:, y:y + h, x:x + w], p[:, :h, :w].astype(np.float16))
    return StructureMap(probs.argmax(0), mpp_map, mpp, model.n_classes)


def map_structures(reader: SlideReader, mpp: float, cfg: Config) -> StructureMap:
    if cfg.structures.model == "unet":
        return unet_structures(reader, mpp, cfg)
    return heuristic_structures(reader, mpp, cfg)
