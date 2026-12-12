"""Single config object. Every tunable number in the pipeline lives here (see configs/default.yaml)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

STRUCTURES = {0: "background", 1: "glomerulus", 2: "tubule", 3: "vessel", 4: "interstitium"}
STRUCTURE_IDS = {v: k for k, v in STRUCTURES.items()}


@dataclass
class DataCfg:
    slide_exts: list = field(default_factory=lambda: [
        ".svs", ".ndpi", ".scn", ".mrxs", ".tif", ".tiff", ".vms", ".vmu", ".bif", ".czi"])
    image_exts: list = field(default_factory=lambda: [".png", ".jpg", ".jpeg", ".bmp"])
    table_exts: list = field(default_factory=lambda: [".csv", ".tsv", ".parquet", ".xlsx", ".json"])
    manifest_csv: str | None = None          # optional slide_id,patient_id,stain,scanner,site,... overrides
    clinical_path: str | None = None         # optional clinical table (any tabular format)
    clinical_keys: list = field(default_factory=lambda: ["patient_id", "participant_id", "slide_id"])
    patient_regex: str | None = None         # regex with one group -> patient id, applied to file stem
    stain_map: dict = field(default_factory=dict)   # {"token": "H&E"} extra filename tokens
    holdout_frac: float = 0.2                # patients locked away from discovery from day one
    reference_values: list = field(default_factory=lambda: ["reference", "healthy", "living donor", "normal"])
    reference_column: str | None = None      # clinical column that marks healthy reference tissue
    assumed_mpp: float = 0.25                # used only when a file carries no pixel size
    probe_workers: int = 8


@dataclass
class PrepareCfg:
    target_mpp: float = 0.25                 # ~40x
    tile_size: int = 224                     # pattern tiles
    thumb_max: int = 2048
    min_object_mm2: float = 0.05
    min_tissue_frac: float = 0.5             # tile kept only if > this much tissue (mask level)
    blur_min: float = 40.0                   # variance of Laplacian
    pen_max: float = 0.02
    dark_max: float = 0.35                   # fold proxy
    stain_norm: str = "macenko"              # macenko | none
    stain_reference: str | None = None       # optional reference image path
    max_tiles_per_slide: int | None = None   # safety cap for debugging


@dataclass
class StructuresCfg:
    model: str = "heuristic"                 # heuristic | unet
    checkpoint: str | None = None
    target_mpp: float = 1.0                  # ~10x
    max_map_dim: int = 8000
    window: int = 512
    overlap: int = 64


@dataclass
class FeaturesCfg:
    backbones: list = field(default_factory=lambda: ["h-optimus-0", "prov-gigapath"])
    weights: dict = field(default_factory=dict)      # {"h-optimus-0": "/models/h_optimus_0.bin"}
    adapter: dict = field(default_factory=dict)      # {"h-optimus-0": "/models/adapter_h0.pt"}
    batch_size: int = 128
    device: str = "auto"
    fp16: bool = True
    allow_noncommercial: bool = False


@dataclass
class ScanCfg:
    k: int = 50
    n_folds: int = 10                        # patient folds so neighbours always come from OTHER patients
    flag_quantile: float = 0.985             # flag the top 1.5% most unusual tiles per group
    min_group_size: int = 500
    min_area_tiles: int = 3
    eps_factor: float = 1.6                  # DBSCAN radius in tile widths
    iforest_max_fit: int = 200_000
    use_reference_for_cutoff: bool = True
    ae: dict = field(default_factory=dict)   # {"h-optimus-0": "models/ae_h-optimus-0.pt"} optional extra score


@dataclass
class CellsCfg:
    segmenter: str = "classical"             # classical | stardist | cellpose
    tile_size: int = 512
    overlap: int = 64
    max_tiles_per_area: int = 12
    normal_patients: int = 300
    normal_tiles_per_patient: int = 6
    neighbour_radius_um: float = 50.0
    texture: bool = True


@dataclass
class DiscoverCfg:
    z_thresh: float = 3.0
    min_z_measures: int = 2
    min_patients: int = 10
    pca_dim: int = 24
    knn: int = 15
    leiden_resolution: float = 0.8
    agree_jaccard: float = 0.4
    max_patient_share: float = 0.5


@dataclass
class ValidateCfg:
    batch_auc_max: float = 0.70
    damage_frac_max: float = 0.30
    stability_runs: int = 10
    stability_min_pass: int = 8
    stability_jaccard: float = 0.5
    holdout_alpha: float = 0.05
    min_holdout_patients: int = 3
    known_lesion_dir: str | None = None      # folder of labelled example tiles from a pathologist


@dataclass
class RuntimeCfg:
    seed: int = 42
    workers: int = 4
    log_level: str = "INFO"


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    prepare: PrepareCfg = field(default_factory=PrepareCfg)
    structures: StructuresCfg = field(default_factory=StructuresCfg)
    features: FeaturesCfg = field(default_factory=FeaturesCfg)
    scan: ScanCfg = field(default_factory=ScanCfg)
    cells: CellsCfg = field(default_factory=CellsCfg)
    discover: DiscoverCfg = field(default_factory=DiscoverCfg)
    validate: ValidateCfg = field(default_factory=ValidateCfg)
    runtime: RuntimeCfg = field(default_factory=RuntimeCfg)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _update(obj: Any, values: dict) -> None:
    for k, v in (values or {}).items():
        if not hasattr(obj, k):
            raise KeyError(f"Unknown config key: {k}")
        cur = getattr(obj, k)
        if dataclasses.is_dataclass(cur):
            _update(cur, v)
        else:
            setattr(obj, k, v)


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    if path:
        with open(path) as f:
            _update(cfg, yaml.safe_load(f) or {})
    if overrides:
        _update(cfg, overrides)
    return cfg
