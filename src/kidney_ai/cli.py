from __future__ import annotations

import argparse
import os
import sys

from .config import load_config
from .pipeline import STAGES, Pipeline


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
        argv = ["run"] + argv                      # `docker run kidney-ai --input /slides --output /results`
    ap = argparse.ArgumentParser("kidney-ai")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the discovery pipeline (resumable)")
    r.add_argument("--input", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--config")
    r.add_argument("--stages", nargs="*", choices=STAGES)
    r.add_argument("--force", action="store_true")
    r.add_argument("--set", nargs="*", default=[], help="override e.g. scan.k=30 features.backbones=debug")

    i = sub.add_parser("inventory", help="list and probe every input file")
    i.add_argument("--input", required=True)
    i.add_argument("--output", required=True)
    i.add_argument("--config")

    t = sub.add_parser("train", help="training pipeline")
    t.add_argument("what", choices=["adapter", "unet", "anomaly-ae", "normal-gmm", "all"])
    t.add_argument("--run", required=True, help="output folder of a finished/partial `run` (tiles, features, scan)")
    t.add_argument("--config")
    t.add_argument("--masks", help="folder with image/mask pairs or QuPath GeoJSON for the U-Net")
    t.add_argument("--epochs", type=int, default=None)
    t.add_argument("--set", nargs="*", default=[])

    s = sub.add_parser("make-synthetic", help="write a small synthetic slide set for smoke tests")
    s.add_argument("--output", required=True)
    s.add_argument("--patients", type=int, default=12)

    a = ap.parse_args(argv)
    if a.cmd == "make-synthetic":
        from .synthetic import make_dataset
        make_dataset(a.output, a.patients)
        return 0
    cfg = load_config(getattr(a, "config", None) or os.environ.get("KIDNEY_AI_CONFIG"), _parse_overrides(getattr(a, "set", [])))
    if a.cmd == "inventory":
        p = Pipeline(cfg, a.input, a.output)
        p.run(["inventory"])
    elif a.cmd == "run":
        Pipeline(cfg, a.input, a.output).run(a.stages, a.force)
    elif a.cmd == "train":
        from .training.train import run_training
        run_training(a.what, cfg, a.run, masks=a.masks, epochs=a.epochs)
    return 0


def _parse_overrides(items):
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            import yaml
            v = yaml.safe_load(v)
        except Exception:
            pass
        d = out
        *path, last = k.split(".")
        for p in path:
            d = d.setdefault(p, {})
        d[last] = v
    return out


if __name__ == "__main__":
    raise SystemExit(main())
