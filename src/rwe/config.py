"""Config loading. All study definitions come from YAML so they are versioned and hashed."""
from __future__ import annotations
import hashlib
from pathlib import Path
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_yaml(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Config:
    """Bundle of all config files. Paths are resolved relative to the project root."""

    def __init__(self, config_dir=None, overrides: dict | None = None, root=None):
        self.config_dir = Path(config_dir) if config_dir else CONFIG_DIR
        self.root = Path(root) if root else self.config_dir.parent
        self.pipeline = load_yaml(self.config_dir / "pipeline.yaml")
        self.measurements = load_yaml(self.config_dir / "measurements.yaml")
        self.concept_sets = load_yaml(self.config_dir / "concept_sets.yaml")
        self.crosswalk = load_yaml(self.config_dir / "crosswalk.yaml").get("codes", {})
        self.study_name = (overrides or {}).get("study") or self.pipeline.get("study", "kidney")
        self.study = load_yaml(self.config_dir / "studies" / f"{self.study_name}.yaml")
        for k, v in (overrides or {}).items():
            if k != "study":
                self.pipeline[k] = {**self.pipeline.get(k, {}), **v} if isinstance(v, dict) else v

    def path(self, key: str) -> Path:
        p = Path(self.pipeline["paths"][key])
        return p if p.is_absolute() else self.root / p

    def __getitem__(self, k):
        return self.pipeline[k]

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for name in ["pipeline", "measurements", "concept_sets", "crosswalk", f"studies/{self.study_name}"]:
            f = self.config_dir / f"{name}.yaml"
            if f.exists():
                h.update(f.read_bytes())
        return h.hexdigest()
