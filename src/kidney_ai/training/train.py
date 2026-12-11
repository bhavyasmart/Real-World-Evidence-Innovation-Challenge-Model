"""Training entry point: `kidney-ai train {adapter|unet|anomaly-ae|normal-gmm|all} --run <run folder>`.
Needs a run folder that has at least finished `prepare` (adapter, unet), `features` (anomaly-ae) or `cells` (normal-gmm)."""
from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..utils import get_logger

log = get_logger()


def run_training(what: str, cfg: Config, run_dir: str | Path, masks: str | None = None, epochs: int | None = None):
    run_dir = Path(run_dir)
    todo = ["adapter", "unet", "anomaly-ae", "normal-gmm"] if what == "all" else [what]
    out = {}
    for w in todo:
        log.info("=== training: %s ===", w)
        if w == "adapter":
            from .adapter import train_adapter
            for bb in cfg.features.backbones:
                if bb.startswith("debug"):
                    continue
                out[f"adapter:{bb}"] = train_adapter(run_dir, cfg, bb, **({"epochs": epochs} if epochs else {}))
        elif w == "unet":
            if not masks:
                log.warning("skipping unet: pass --masks <folder of image/mask pairs or QuPath GeoJSON>")
                continue
            from .unet import train_unet
            out["unet"] = train_unet(masks, run_dir, cfg, **({"epochs": epochs} if epochs else {}))
        elif w == "anomaly-ae":
            from .anomaly_ae import train_ae
            for bb in cfg.features.backbones:
                out[f"ae:{bb}"] = train_ae(run_dir, cfg, bb, **({"epochs": epochs} if epochs else {}))
        elif w == "normal-gmm":
            from .normal_gmm import fit_normal_gmm
            out["normal-gmm"] = fit_normal_gmm(run_dir, cfg)
    return out
