"""Pretrained pathology backbones behind one interface: embed(uint8 [N,H,W,3]) -> float32 [N,D].

'debug' needs no weights or torch (colour/texture/nuclei statistics) and is used by the tests.
Hub ids below follow each model's public model card; verify them (and gated-access approval) in Stage A.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..utils import get_logger

log = get_logger()

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
REGISTRY = {
    "h-optimus-0": dict(kind="timm", hub="hf-hub:bioptimus/H-optimus-0", dim=1536,
                        mean=(0.707223, 0.578729, 0.703617), std=(0.211883, 0.230117, 0.177517),
                        kwargs=dict(init_values=1e-5, dynamic_img_size=False), licence="Apache-2.0"),
    "prov-gigapath": dict(kind="timm", hub="hf_hub:prov-gigapath/prov-gigapath", dim=1536,
                          mean=IMAGENET[0], std=IMAGENET[1], kwargs={}, licence="Apache-2.0"),
    "hibou-l": dict(kind="hf", hub="histai/hibou-L", dim=1024, mean=(0.7068, 0.5755, 0.722),
                    std=(0.195, 0.2316, 0.1816), licence="Apache-2.0"),
    "midnight": dict(kind="hf", hub="kaiko-ai/midnight", dim=3072, mean=IMAGENET[0], std=IMAGENET[1],
                     licence="MIT"),
    # non-commercial: only with features.allow_noncommercial=true, never in a product
    "uni": dict(kind="timm", hub="hf-hub:MahmoodLab/UNI", dim=1024, mean=IMAGENET[0], std=IMAGENET[1],
                kwargs=dict(init_values=1e-5, dynamic_img_size=True), licence="CC-BY-NC-ND-4.0"),
    "virchow2": dict(kind="timm", hub="hf-hub:paige-ai/Virchow2", dim=2560, mean=IMAGENET[0], std=IMAGENET[1],
                     kwargs={}, licence="CC-BY-NC-ND-4.0"),
    "debug": dict(kind="debug", dim=48, licence="n/a"),
    "debug2": dict(kind="debug2", dim=32, licence="n/a"),
}


class DebugBackbone:
    """Cheap hand-made descriptor: colour stats, gradient stats, nuclei-blob size/count/darkness."""
    name = "debug"
    dim = 48

    def embed(self, batch: np.ndarray) -> np.ndarray:
        out = []
        for t in batch:
            f = []
            for c in range(3):
                ch = t[..., c].astype(np.float32)
                f += [ch.mean(), ch.std(), *np.percentile(ch, [10, 50, 90])]
            gray = cv2.cvtColor(t, cv2.COLOR_RGB2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            mag = np.sqrt(gx ** 2 + gy ** 2)
            f += [mag.mean(), mag.std()]
            hist = np.histogram(gray, bins=16, range=(0, 256))[0] / gray.size
            f += list(hist)
            thr = np.percentile(gray, 12)
            dark = (gray <= thr).astype(np.uint8)
            n, _, st, _ = cv2.connectedComponentsWithStats(dark)
            areas = st[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
            f += [float(areas.mean()), float(areas.max()), float(n - 1), float(gray[dark > 0].mean() if dark.any() else 0)]
            od = -np.log((t.astype(np.float32) + 1) / 240.0)
            f += [od[..., 0].mean(), od[..., 1].mean(), od[..., 2].mean(), od.sum(-1).std(), 0.0, 0.0]
            out.append(f[: self.dim] + [0.0] * (self.dim - len(f)))
        x = np.asarray(out, np.float32)
        return x


class Debug2Backbone(DebugBackbone):
    """A second, different view of the same statistics (random rotation) to exercise two-model agreement in tests."""
    name = "debug2"
    dim = 32

    def embed(self, batch):
        x = super().embed(batch)
        x = (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6) if len(x) > 1 else x
        W = np.random.default_rng(7).normal(size=(x.shape[1], self.dim)).astype(np.float32)
        return x @ W


class TorchBackbone:
    def __init__(self, name: str, weights: str | None, adapter: str | None, device: str, fp16: bool):
        import torch
        spec = REGISTRY[name]
        self.name, self.dim = name, spec["dim"]
        self.torch = torch
        self.device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else
                                   ("cpu" if device == "auto" else device))
        self.fp16 = fp16 and self.device.type == "cuda"
        if spec["kind"] == "timm":
            import timm
            kw = dict(spec.get("kwargs", {}))
            if weights and Path(weights).is_dir():          # snapshot made by scripts/download_weights.py
                model = timm.create_model(f"local-dir:{weights}", pretrained=True, num_classes=0, **kw)
            elif weights:
                model = timm.create_model(_arch(name),
                                          pretrained=False, num_classes=0, **kw)
                state = torch.load(weights, map_location="cpu")
                model.load_state_dict(state, strict=False)
            else:
                model = timm.create_model(spec["hub"], pretrained=True, num_classes=0, **kw)
            self.model = model
            self._call = lambda x: self.model(x)
        else:
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(weights or spec["hub"], trust_remote_code=True)
            self._call = self._hf_forward
        self.model.eval().to(self.device)
        self.mean = torch.tensor(spec["mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(spec["std"], device=self.device).view(1, 3, 1, 1)
        self.adapter = None
        if adapter:
            from ..training.adapter import load_adapter
            self.adapter = load_adapter(adapter).to(self.device).eval()
            self.dim = self.adapter.out_dim

    def _hf_forward(self, x):
        o = self.model(pixel_values=x)
        if getattr(o, "pooler_output", None) is not None:
            return o.pooler_output
        h = o.last_hidden_state
        return self.torch.cat([h[:, 0], h[:, 1:].mean(1)], -1) if self.name == "midnight" else h[:, 0]

    def embed(self, batch: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        with torch.inference_mode(), torch.autocast(self.device.type, enabled=self.fp16):
            f = self._call(x)
            if self.adapter is not None:
                f = self.adapter(f.float())
        return f.float().cpu().numpy()


def _arch(name: str) -> str:
    return {"h-optimus-0": "vit_giant_patch14_reg4_dinov2", "prov-gigapath": "vit_giant_patch14_dinov2",
            "uni": "vit_large_patch16_224", "virchow2": "vit_huge_patch14_224"}[name]


def load_backbone(name: str, cfg) -> "DebugBackbone | TorchBackbone":
    if name not in REGISTRY:
        raise KeyError(f"Unknown backbone {name}; choose from {list(REGISTRY)}")
    spec = REGISTRY[name]
    if spec["licence"].startswith("CC-BY-NC") and not cfg.features.allow_noncommercial:
        raise PermissionError(f"{name} is non-commercial ({spec['licence']}). Set features.allow_noncommercial "
                              "only after confirming your use is permitted.")
    if spec["kind"] == "debug":
        return DebugBackbone()
    if spec["kind"] == "debug2":
        return Debug2Backbone()
    return TorchBackbone(name, cfg.features.weights.get(name), cfg.features.adapter.get(name),
                         cfg.features.device, cfg.features.fp16)
