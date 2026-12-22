"""Scalable, explicitly artificial heterogeneous OMOP sources. Never clinical evidence."""
import argparse
import json
from pathlib import Path
import numpy as np
import yaml
from . import GENERATORS
from .io import write_site
from ..config import Config

def profiles(study,sites,seed):
    rng=np.random.default_rng(seed)
    bases=list(GENERATORS[study].DEFAULT_SITES.values())
    for i in range(sites):
        p=dict(bases[i%len(bases)])
        if study=="kidney":
            for k,lo,hi in [("tests_per_year",.8,4.5),("uacr_frac",.04,.85),("cond_rec",.45,.99),("drug_rec",.25,.99),("loss_frac",.03,.35)]:
                p[k]=float(rng.uniform(lo,hi))
        else:
            for k,lo,hi in [("visit_capture",.45,.99),("lab_av",.3,.99),("loss_frac",.03,.35),("cond_rec",.45,.99)]:
                p[k]=float(rng.uniform(lo,hi))
        p["age_min"]=int(rng.integers(30 if study=="cancer" else 40,50))
        p["age_max"]=int(rng.integers(77,90))
        p["risk_offset"]=float(rng.uniform(-.8,.8))
        p["missing_unit_rate"]=float(rng.uniform(0,.06))
        yield f"site_{i:02d}",p

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study",choices=["kidney","cancer"],required=True)
    ap.add_argument("--out",required=True); ap.add_argument("--sites",type=int,default=8)
    ap.add_argument("--per-site",type=int,default=2000); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--format",choices=["parquet","csv"],default="parquet")
    a=ap.parse_args()
    if not 4<=a.sites<=50 or not 50<=a.per_site<=100000:
        ap.error("sites 4–50 and per-site 50–100000; increase gradually based on RAM/disk")
    out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=False)
    cfg=Config(overrides={"study":a.study}); mod=GENERATORS[a.study]
    sources=[]; manifest=[]
    for i,(site,p) in enumerate(profiles(a.study,a.sites,a.seed)):
        tables=mod.generate_site(site,a.per_site,a.seed+1000+i,p,cfg.concept_sets,cfg.measurements)
        rng=np.random.default_rng(a.seed+5000+i)
        m=tables["measurement"]
        m.loc[rng.random(len(m))<p["missing_unit_rate"],"unit_source_value"]=None
        write_site(tables,out/site,a.format)
        sources.append({"path":str(out/site),"site_id":site,"format":a.format})
        manifest.append({"site":site,"profile":p,"rows":{k:len(v) for k,v in tables.items()}})
        print(f"{site}: {a.per_site} artificial patients",flush=True)
    (out/"sources.yaml").write_text(yaml.safe_dump({"sources":sources}))
    (out/"SYNTHETIC_ONLY.json").write_text(json.dumps({"source":"synthetic","study":a.study,"seed":a.seed,"sites":manifest},indent=2))
if __name__=="__main__": main()
