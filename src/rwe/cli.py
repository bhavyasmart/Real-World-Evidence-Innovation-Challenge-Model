"""Command line: rwe inspect | synth | ingest | build | simulate | run"""
from __future__ import annotations
import argparse, json, logging, shutil, sys
from pathlib import Path
import yaml
from .config import Config
from . import pipeline as P


def _cfg(a) -> Config:
    return Config(config_dir=a.config_dir, overrides={"study": a.study} if a.study else None, root=a.root)


def cmd_inspect(a):
    from .ingest.readers import read_any, detect_format
    from .ingest.mappers import infer_table
    frames = read_any(a.path)
    print(f"format: {detect_format(a.path)}")
    for name, df in frames.items():
        print(f"- {name:28s} rows={len(df):>8}  -> OMOP table: {infer_table(name, df) or ('FHIR' if name.startswith('fhir:') else 'UNMAPPED')}")
        if not name.startswith("fhir:"):
            print("    columns:", ", ".join(map(str, df.columns[:15])))


def cmd_synth(a):
    cfg = _cfg(a)
    out = Path(a.out)
    if out.exists() and a.force:
        shutil.rmtree(out)
    srcs = P_make(cfg, out, a)
    (out / "sources.yaml").write_text(yaml.safe_dump({"sources": srcs}))
    print(f"wrote {len(srcs)} synthetic sites to {out}  (sources: {out/'sources.yaml'})")


def P_make(cfg, out, a):
    from .synthetic import make_synthetic
    return make_synthetic(cfg.study_name, out, cfg, n_per_site=a.n, seed=a.seed)


def _sources(a, cfg):
    if a.sources:
        return P.load_sources_file(a.sources, cfg.root)
    if a.path:
        return [{"path": a.path, "site_id": a.site}]
    raise SystemExit("Give --sources FILE.yaml or --path PATH --site NAME")


def cmd_ingest(a):
    cfg = _cfg(a)
    reps = [P.ingest_one(cfg, s) for s in _sources(a, cfg)]
    bad = [r for r in reps if r["errors"]]
    print(f"ingested {len(reps)} source(s); {len(bad)} with errors")
    return reps


def cmd_build(a):
    cfg = _cfg(a)
    res = P.build_study(cfg)
    print(f"{cfg.study_name}: cohort={len(res['cohort'])}  primary={int(res['cohort']['in_primary'].sum())}  features kept={len(res['final_features'])}")
    return res


def cmd_simulate(a):
    print(P.simulate(_cfg(a)))


def cmd_run(a):
    cfg = _cfg(a)
    sources = _sources(a, cfg)
    ids = [s.get("site_id") or cfg["ingest"]["default_site_id"] for s in sources]
    if len(ids)!=len(set(ids)): raise ValueError("Duplicate site IDs in source configuration")
    base = P.staging_dir(cfg)/"omop"
    stale = {p.name for p in base.iterdir() if p.is_dir()} - set(ids) if base.exists() else set()
    if stale: raise ValueError("Staged sites not in this run: use a fresh isolated root")
    reps = [P.ingest_one(cfg, s) for s in sources]
    if any(r["errors"] for r in reps): raise ValueError("Ingest failed; do not train on a partial/stale cohort")
    res = P.build_study(cfg)
    if a.simulate:
        print(P.simulate(cfg))
    man = P.write_manifest(cfg, reps, res)
    print(json.dumps(man["outputs"], indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser("rwe")
    ap.add_argument("--config-dir"); ap.add_argument("--root"); ap.add_argument("--study", choices=["kidney", "cancer"])
    ap.add_argument("-v", "--verbose", action="store_true")
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("inspect"); s.add_argument("path"); s.set_defaults(f=cmd_inspect)
    s = sp.add_parser("synth"); s.add_argument("--out", required=True); s.add_argument("--n", type=int, default=400)
    s.add_argument("--seed", type=int, default=0); s.add_argument("--force", action="store_true"); s.set_defaults(f=cmd_synth)
    for name, fn in [("ingest", cmd_ingest), ("run", cmd_run)]:
        s = sp.add_parser(name); s.add_argument("--sources"); s.add_argument("--path"); s.add_argument("--site", default="site_1")
        s.set_defaults(f=fn)
        if name == "run":
            s.add_argument("--simulate", action="store_true")
    sp.add_parser("build").set_defaults(f=cmd_build)
    sp.add_parser("simulate").set_defaults(f=cmd_simulate)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(message)s")
    a.f(a)


if __name__ == "__main__":
    main()
