"""One-command orchestrator. Every stage reads the previous stage's files and writes its own, so any stage
can be re-run alone and a crash never means starting over."""
from __future__ import annotations

import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .cells.run import cell_tile_boxes, measure_slide_region
from .cells.segment import load_segmenter
from .config import STRUCTURES, Config
from .discover import area_table, discover_patterns, score_cells
from .features.backbones import load_backbone
from .features.extract import _slide_stain_params, build_stain_bank, extract_slide
from .io.inventory import assign_split, build_manifest
from .io.readers import open_slide
from .normal import build_reference, sample_normal_tiles
from .prepare.tiling import prepare_slide
from .report import describe_pattern, gallery, heatmap, write_outputs
from .scan.anomaly import find_areas, score_tiles
from .structures.segment import StructureMap, map_structures
from .utils import get_logger, read_json, set_seed, write_json, write_parquet
from .validate import validate_patterns

STAGES = ["inventory", "prepare", "structures", "features", "scan", "cells", "normal", "discover", "validate", "report"]
tag_of = lambda bb: bb.replace("-", "_")


class Pipeline:
    def __init__(self, cfg: Config, input_path: str | Path, out_dir: str | Path):
        self.cfg, self.input, self.out = cfg, Path(input_path), Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = get_logger(level=cfg.runtime.log_level, logfile=self.out / "run.log")
        set_seed(cfg.runtime.seed)
        self.timings: dict = {}
        self.failures: list = []

    # ------------------------------------------------------------------ helpers
    def manifest(self) -> pd.DataFrame:
        m = pd.read_parquet(self.out / "inventory.parquet")
        return m[m.ok].reset_index(drop=True)

    def _each(self, rows: pd.DataFrame, fn, stage: str, workers: int | None = None):
        def safe(row):
            try:
                return fn(row)
            except Exception as e:
                self.log.error("[%s] %s failed: %s", stage, row["slide_id"], e)
                self.log.debug(traceback.format_exc())
                self.failures.append({"stage": stage, "slide_id": row["slide_id"], "error": str(e)[:300]})
                return None
        recs = [r for _, r in rows.iterrows()]
        with ThreadPoolExecutor(workers or self.cfg.runtime.workers) as ex:
            out = list(ex.map(safe, recs))
        return [o for o in out if o is not None]

    def _tile_tables(self, only_clean=True) -> pd.DataFrame:
        parts = []
        for p in sorted((self.out / "tiles").glob("*.parquet")):
            t = pd.read_parquet(p)
            parts.append(t[t.qc_pass] if only_clean else t)
        return pd.concat(parts, ignore_index=True)

    # ------------------------------------------------------------------ stages
    def stage_inventory(self, force=False):
        m = assign_split(build_manifest(self.input, self.cfg), self.cfg, self.out)
        write_parquet(m, self.out / "inventory.parquet")
        bad = m[~m.ok]
        if len(bad):
            bad[["path", "error"]].to_csv(self.out / "unreadable_files.csv", index=False)
            self.log.warning("%d unreadable files listed in unreadable_files.csv", len(bad))
        self.log.info("inventory: %d usable images, %d patients (%s)", int(m.ok.sum()), m.patient_id.nunique(),
                      m.drop_duplicates("patient_id").split.value_counts().to_dict())

    def stage_prepare(self, force=False):
        res = self._each(self.manifest(), lambda r: prepare_slide(r, self.cfg, self.out, force), "prepare")
        self.log.info("prepare: %d slides, %d tiles", len(res), sum(r["n_tiles"] for r in res))

    def stage_structures(self, force=False):
        def one(r):
            p = self.out / "structures" / f"{r['slide_id']}.npz"
            if p.exists() and not force:
                return 1
            with open_slide(r["path"], self.cfg.data.assumed_mpp) as rd:
                map_structures(rd, float(r["mpp"]), self.cfg).save(p)
            return 1
        self._each(self.manifest(), one, "structures", workers=1 if self.cfg.structures.model == "unet" else None)

    def stage_features(self, force=False):
        m = self.manifest()
        bank = build_stain_bank(m, self.cfg, self.out)
        for bb in self.cfg.features.backbones:
            net = load_backbone(bb, self.cfg)
            self.log.info("features: %s", bb)
            for _, r in m.iterrows():
                tp = self.out / "tiles" / f"{r['slide_id']}.parquet"
                if not tp.exists():
                    continue
                try:
                    extract_slide(r, pd.read_parquet(tp), net, bank, self.cfg, self.out, force)
                except Exception as e:
                    self.log.error("[features] %s/%s failed: %s", bb, r["slide_id"], e)
                    self.failures.append({"stage": f"features:{bb}", "slide_id": r["slide_id"], "error": str(e)[:300]})

    def stage_scan(self, force=False):
        cfg, m = self.cfg, self.manifest().set_index("slide_id")
        tiles = self._tile_tables()
        tiles = tiles[tiles.slide_id.isin(m.index)].reset_index(drop=True)
        for c in ["patient_id", "stain", "split", "is_reference", "scanner", "site"]:
            tiles[c] = tiles.slide_id.map(m[c])
        struct = np.full(len(tiles), "interstitium", dtype=object)
        for sid, idx in tiles.groupby("slide_id").indices.items():
            sp = self.out / "structures" / f"{sid}.npz"
            if sp.exists():
                sub = tiles.iloc[idx]
                fr = StructureMap.load(sp).fractions(sub.x, sub.y, int(sub.footprint.iloc[0]))
                best = np.where(fr[:, 1:].sum(1) > 0, fr[:, 1:].argmax(1) + 1, 4)
                struct[idx] = [STRUCTURES[b] for b in best]
        tiles["structure"] = struct
        feats = {}
        for bb in cfg.features.backbones:
            arr = []
            for sid, t in tiles.groupby("slide_id", sort=False):
                z = np.load(self.out / "features" / bb / f"{sid}.npz")
                assert (z["tile_id"] == t.tile_id.to_numpy()).all(), f"feature/tile mismatch for {sid}"
                arr.append(z["feat"])
            feats[bb] = np.concatenate(arr).astype(np.float32)
        order = tiles.groupby("slide_id", sort=False).indices
        tiles = pd.concat([tiles.iloc[i] for i in order.values()]).reset_index(drop=True)
        for bb in cfg.features.backbones:
            tiles = score_tiles(tiles, feats[bb], cfg.scan, cfg.runtime.seed, tag_of(bb))
        for bb, ck in (cfg.scan.ae or {}).items():                  # optional autoencoder signal
            if bb in feats:
                from .training.anomaly_ae import ae_scores
                tiles[f"ae_{tag_of(bb)}"] = ae_scores(ck, feats[bb])
        t0 = tag_of(cfg.features.backbones[0])
        areas, area_of = find_areas(tiles, f"flag_{t0}", f"score_{t0}", cfg.scan)
        tiles["area_id"] = area_of.values
        write_parquet(tiles, self.out / "scan" / "tiles_scored.parquet")
        write_parquet(areas, self.out / "scan" / "areas.parquet")
        for bb in cfg.features.backbones:
            idx = tiles.groupby("area_id").indices
            mean = np.stack([feats[bb][idx[a]].mean(0) for a in areas.area_id]) if len(areas) else np.zeros((0, feats[bb].shape[1]))
            np.save(self.out / "scan" / f"area_feats_{tag_of(bb)}.npy", mean)
        self.log.info("scan: %d tiles, %d flagged, %d unusual areas", len(tiles), int(tiles[f"flag_{t0}"].sum()), len(areas))

    def stage_cells(self, force=False):
        cfg = self.cfg
        tiles = pd.read_parquet(self.out / "scan" / "tiles_scored.parquet")
        areas = pd.read_parquet(self.out / "scan" / "areas.parquet")
        m = self.manifest().set_index("slide_id")
        t0 = tag_of(cfg.features.backbones[0])
        normal = sample_normal_tiles(tiles, f"score_{t0}", cfg.cells.normal_patients, cfg.cells.normal_tiles_per_patient, cfg.runtime.seed)
        write_parquet(normal[["slide_id", "tile_id"]], self.out / "cells" / "normal_tiles.parquet")
        seg = load_segmenter(cfg.cells.segmenter)
        bank = build_stain_bank(m.reset_index(), cfg, self.out)
        rng = np.random.default_rng(cfg.runtime.seed)
        slides = sorted(set(areas.slide_id) | set(normal.slide_id))
        for sid in slides:
            outp = self.out / "cells" / f"{sid}.parquet"
            if outp.exists() and not force:
                continue
            row = m.loc[sid]
            mpp = float(row["mpp"])
            boxes = []                                            # (x0, y0, x1, y1, tag)
            for _, a in areas[areas.slide_id == sid].iterrows():
                t = tiles[tiles.area_id == a.area_id]
                t = t.sample(min(len(t), cfg.cells.max_tiles_per_area), random_state=int(rng.integers(1e9)))
                boxes += [(x, y, x + f, y + f, dict(area_id=a.area_id, is_normal_sample=False)) for x, y, f in zip(t.x, t.y, t.footprint)]
            nt = normal[normal.slide_id == sid]
            boxes += [(x, y, x + f, y + f, dict(area_id="", is_normal_sample=True)) for x, y, f in zip(nt.x, nt.y, nt.footprint)]
            try:
                sp = self.out / "structures" / f"{sid}.npz"
                smap = StructureMap.load(sp) if sp.exists() else None
                with open_slide(row["path"], cfg.data.assumed_mpp) as rd:
                    src = _slide_stain_params(rd, row["stain"], bank) if cfg.prepare.stain_norm == "macenko" else None
                    xy = cell_tile_boxes([b[:4] for b in boxes], mpp, cfg)
                    cells = measure_slide_region(rd, sid, row["stain"], xy, seg, bank, src, smap, cfg, mpp, {})
                if cells.empty:
                    write_parquet(pd.DataFrame(), outp)
                    continue
                keep, assigned = [], np.zeros(len(cells), bool)
                for x0, y0, x1, y1, tag in sorted(boxes, key=lambda b: b[4]["is_normal_sample"]):
                    sel = (~assigned) & (cells.x >= x0) & (cells.x < x1) & (cells.y >= y0) & (cells.y < y1)
                    if sel.any():
                        c = cells[sel].copy()
                        for k, v in tag.items():
                            c[k] = v
                        keep.append(c)
                        assigned |= sel.to_numpy()
                out = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame()
                if len(out):
                    out["patient_id"], out["split"] = row["patient_id"], row["split"]
                    out["cell_id"] = [f"{sid}_{i}" for i in range(len(out))]
                write_parquet(out, outp)
            except Exception as e:
                self.log.error("[cells] %s failed: %s", sid, e)
                self.failures.append({"stage": "cells", "slide_id": sid, "error": str(e)[:300]})

    def _all_cells(self) -> pd.DataFrame:
        parts = [pd.read_parquet(p) for p in sorted((self.out / "cells").glob("*.parquet")) if p.name != "normal_tiles.parquet"]
        parts = [p for p in parts if len(p)]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def stage_normal(self, force=False):
        cells = self._all_cells()
        if cells.empty:
            raise RuntimeError("no cells were measured; cannot build the normal reference")
        base = cells[(cells.is_normal_sample == True) & (cells.split == "discovery")]  # noqa: E712
        if len(base) < 100:
            self.log.warning("few normal-sample cells (%d); using all discovery cells for the reference", len(base))
            base = cells[cells.split == "discovery"]
        ref = build_reference(base)
        write_parquet(ref, self.out / "normal" / "reference.parquet")
        self.log.info("normal reference: %d (stain, structure, measure) ranges", len(ref))

    def stage_discover(self, force=False):
        cfg = self.cfg
        areas = pd.read_parquet(self.out / "scan" / "areas.parquet")
        cells = score_cells(self._all_cells(), pd.read_parquet(self.out / "normal" / "reference.parquet"), cfg.discover, cfg.runtime.seed)
        write_parquet(cells, self.out / "discover" / "cell_scores.parquet")
        at = area_table(areas, cells)
        feats = {bb: np.load(self.out / "scan" / f"area_feats_{tag_of(bb)}.npy") for bb in cfg.features.backbones}
        a, pats, _, X, lab = discover_patterns(at, feats, cfg.discover, cfg.runtime.seed)
        write_parquet(a, self.out / "discover" / "areas_patterns.parquet")
        write_parquet(pats, self.out / "discover" / "patterns.parquet")
        np.save(self.out / "discover" / "X_primary.npy", X[cfg.features.backbones[0]])
        self.log.info("discover: %d candidate patterns", len(pats))

    def _known_protos(self):
        d = self.cfg.validate.known_lesion_dir
        if not d:
            return None
        import cv2
        net = load_backbone(self.cfg.features.backbones[0], self.cfg)
        protos = {}
        for sub in sorted(Path(d).iterdir()):
            imgs = [cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (self.cfg.prepare.tile_size,) * 2), cv2.COLOR_BGR2RGB)
                    for p in sub.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
            if imgs:
                protos[sub.name] = net.embed(np.stack(imgs)).mean(0)
        return protos

    def stage_validate(self, force=False):
        cfg = self.cfg
        a = pd.read_parquet(self.out / "discover" / "areas_patterns.parquet")
        pats = pd.read_parquet(self.out / "discover" / "patterns.parquet")
        X = np.load(self.out / "discover" / "X_primary.npy")
        raw = np.load(self.out / "scan" / f"area_feats_{tag_of(cfg.features.backbones[0])}.npy")
        a2, vp = validate_patterns(a, pats, X, raw, self._tile_tables(only_clean=False), self.manifest(),
                                   cfg.validate, cfg.discover, cfg.runtime.seed, self._known_protos())
        write_parquet(a2, self.out / "validate" / "areas_assigned.parquet")
        write_parquet(vp, self.out / "validate" / "patterns_validated.parquet")
        self.log.info("validate: %s", vp.status.value_counts().to_dict())

    def stage_report(self, force=False):
        cfg, m = self.cfg, self.manifest()
        a = pd.read_parquet(self.out / "validate" / "areas_assigned.parquet")
        vp = pd.read_parquet(self.out / "validate" / "patterns_validated.parquet")
        tiles = pd.read_parquet(self.out / "scan" / "tiles_scored.parquet")
        ref = pd.read_parquet(self.out / "normal" / "reference.parquet")
        cells = pd.read_parquet(self.out / "discover" / "cell_scores.parquet")
        t0 = tag_of(cfg.features.backbones[0])
        descr = {int(c): describe_pattern(a[(a.pattern_assigned == c)], ref) for c in vp.pattern}
        for _, r in m.iterrows():
            ts = tiles[tiles.slide_id == r["slide_id"]]
            if len(ts):
                heatmap(r, ts, a[a.slide_id == r["slide_id"]], f"score_{t0}", self.out / "report" / "heatmaps" / f"{r['slide_id']}.png", cfg)
        gallery(vp[vp.status != "drop"], a, m, descr, cfg, self.out / "report")
        write_outputs(self.out, m, a, vp, descr, cfg.to_dict())
        write_json({"version": __version__, "seed": cfg.runtime.seed, "n_slides": len(m), "patterns": vp.status.value_counts().to_dict(),
                    "timings_s": self.timings, "failures": self.failures, "config": cfg.to_dict()}, self.out / "report" / "summary.json")

    # ------------------------------------------------------------------ run
    def run(self, stages: list[str] | None = None, force: bool = False):
        for s in (stages or STAGES):
            t = time.time()
            self.log.info("=== stage: %s ===", s)
            getattr(self, f"stage_{s}")(force)
            self.timings[s] = round(time.time() - t, 1)
        if self.failures:
            pd.DataFrame(self.failures).to_csv(self.out / "failures.csv", index=False)
        return self.out
