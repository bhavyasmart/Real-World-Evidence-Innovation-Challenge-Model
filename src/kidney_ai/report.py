"""Stage G/H: heatmaps, doctor review gallery, CSVs, plain-language pattern descriptions."""
from __future__ import annotations

import html
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .cells.measure import MEASURES
from .io.readers import open_slide
from .normal import fallback_reference
from .config import STRUCTURE_IDS

WORDS = {
    "area_um2": ("larger nuclei", "smaller nuclei"), "roundness": ("rounder nuclei", "more irregular nuclei"),
    "eccentricity": ("more elongated nuclei", "less elongated nuclei"), "solidity": ("smoother nuclear outline", "ragged nuclear outline"),
    "darkness": ("darker nuclei", "paler nuclei"), "h_od": ("more hematoxylin stain", "less hematoxylin stain"),
    "tex_contrast": ("coarser nuclear texture", "smoother nuclear texture"), "tex_homogeneity": ("more uniform nuclear texture", "patchier nuclear texture"),
    "neighbours": ("more crowded cells", "sparser cells"), "nn_dist_um": ("cells further apart", "cells packed closer"),
}


def describe_pattern(sub: pd.DataFrame, ref: pd.DataFrame | None) -> str:
    parts = []
    for m in MEASURES:
        col = f"z_{m}_med"
        if col not in sub or sub[col].notna().sum() == 0:
            continue
        z = float(sub[col].median())
        if abs(z) < 1.5:
            continue
        txt = WORDS[m][0 if z > 0 else 1]
        if ref is not None and not ref.empty:
            r = fallback_reference(ref, sub.stain.mode().iloc[0], STRUCTURE_IDS.get(sub.structure.mode().iloc[0], 4))
            if m in r.index:
                val = r.loc[m, "median"] + z * r.loc[m, "sigma"]
                txt += f" ({val:.2g} vs normal {r.loc[m, 'median']:.2g}; z={z:+.1f})"
        parts.append((abs(z), txt))
    parts.sort(reverse=True)
    body = "; ".join(t for _, t in parts[:4]) or "differences are in tissue arrangement rather than single-cell measurements"
    return f"{sub.structure.mode().iloc[0]} on {sub.stain.mode().iloc[0]}: {body}; {sub.patient_id.nunique()} patients"


def heatmap(row, tiles: pd.DataFrame, areas: pd.DataFrame, score_col: str, out: Path, cfg, max_dim=1600):
    with open_slide(row["path"], cfg.data.assumed_mpp) as r:
        thumb, ds = r.thumbnail(max_dim)
    layer = np.zeros(thumb.shape[:2], np.float32)
    cut = tiles[score_col.replace("score", "cut")].median() if len(tiles) else 1.0
    for x, y, f, s in zip(tiles.x, tiles.y, tiles.footprint, tiles[score_col]):
        if np.isfinite(s):
            x0, y0, x1, y1 = int(x / ds), int(y / ds), int(np.ceil((x + f) / ds)), int(np.ceil((y + f) / ds))
            layer[y0:y1, x0:x1] = s / max(cut, 1e-6)
    painted = layer > 0
    col = cv2.applyColorMap((np.clip(layer / 2.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    col = cv2.cvtColor(col, cv2.COLOR_BGR2RGB)
    over = thumb.copy()
    over[painted] = (0.55 * thumb[painted] + 0.45 * col[painted]).astype(np.uint8)
    for _, a in areas.iterrows():
        cv2.rectangle(over, (int(a.x0 / ds), int(a.y0 / ds)), (int(a.x1 / ds), int(a.y1 / ds)), (255, 255, 255), 2)
        if a.get("pattern_assigned", -1) >= 0:
            cv2.putText(over, f"P{int(a.pattern_assigned)}", (int(a.x0 / ds), max(12, int(a.y0 / ds) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(over, cv2.COLOR_RGB2BGR))


def gallery(pats: pd.DataFrame, areas: pd.DataFrame, manifest: pd.DataFrame, descr: dict, cfg, out_dir: Path, per_pattern=12):
    gdir = out_dir / "gallery"
    gdir.mkdir(parents=True, exist_ok=True)
    paths = manifest.set_index("slide_id").path
    cards = []
    for _, p in pats.iterrows():
        c = int(p.pattern)
        sub = areas[(areas.pattern_assigned == c)].sort_values("mean_score", ascending=False)
        sub = sub.drop_duplicates("patient_id").head(per_pattern)
        imgs = []
        for _, a in sub.iterrows():
            with open_slide(paths[a.slide_id], cfg.data.assumed_mpp) as r:
                cx, cy = (a.x0 + a.x1) / 2, (a.y0 + a.y1) / 2
                half = 112 * cfg.prepare.target_mpp / a.mpp
                img = r.read_tile(int(cx - half), int(cy - half), 224, cfg.prepare.target_mpp)
            name = f"p{c}_{a.area_id}.png"
            cv2.imwrite(str(gdir / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            imgs.append(f'<img src="{name}" width="160" title="{html.escape(a.area_id)}">')
        flag = {"candidate": "#1a7f37", "weak": "#9a6700", "drop": "#cf222e"}[p.status]
        cards.append(
            f'<div style="border:1px solid #ccc;margin:12px;padding:10px"><h3>Pattern {c} '
            f'<span style="color:{flag}">[{p.status}]</span> - {html.escape(p.known_or_new)}</h3>'
            f'<p>{html.escape(descr.get(c, ""))}</p><p>patients={p.n_patients}, areas={p.n_areas}, '
            f'two-model agreement={p.model_agreement:.2f}, batch AUC={p.batch_auc:.2f}, '
            f'held-out p={p.holdout_p}, reasons: {html.escape(str(p.reasons))}</p>{"".join(imgs)}</div>')
    (gdir / "index.html").write_text("<html><body style='font-family:sans-serif'><h1>Review gallery</h1>"
                                     + "".join(cards) + "</body></html>")


def write_outputs(out_dir: Path, manifest, areas, pats, descr, cfg_dict):
    rep = out_dir / "report"
    rep.mkdir(parents=True, exist_ok=True)
    pats = pats.copy()
    pats["description"] = pats.pattern.map(descr)
    pats.sort_values(["status", "n_patients"], ascending=[True, False]).to_csv(rep / "patterns.csv", index=False)
    areas.to_csv(rep / "areas.csv", index=False)
    manifest[["slide_id", "path", "patient_id", "stain", "scanner", "split", "ok", "error"]].to_csv(rep / "image_list.csv", index=False)
    return rep
