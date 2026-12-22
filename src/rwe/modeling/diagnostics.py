"""Frozen-model input drift and aggregate prediction sensitivity diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
from .core import read,verify_keys,digest,dump,numeric,KEYS
from .cli import score

def diagnostics(artifact,data,out):
    path=Path(artifact); meta=json.loads((path/"artifact.json").read_text())
    df=read(data); verify_keys(df)
    if {"outcome","in_primary"} & set(df.columns): raise ValueError("Use score-only data")
    base=score(path,meta,df)
    rng=np.random.default_rng(42)
    rows=[]
    for f in meta["preprocessor"]:
        v=numeric(df,f["name"]); present=np.isfinite(v)
        row={"feature":f["name"],"train_missing":f.get("train_missing_rate"),
             "evaluation_missing":float((~present).mean()),
             "mean_shift_train_sd":float((v[present].mean()-f["mean"])/f["scale"]) if present.any() else None}
        changed=df.copy()
        changed[f["name"]]=rng.permutation(v)
        new=score(path,meta,changed)
        row["mean_absolute_probability_change"]=float(np.abs(base-new).mean())
        rows.append(row)
    result={"artifact_sha256":digest(path/"artifact.json"),"study":meta["study"],
            "warning":"Aggregate permutation sensitivity, not causal attribution or clinical explanation.",
            "features":sorted(rows,key=lambda r:-r["mean_absolute_probability_change"])}
    dest=Path(out); dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): raise FileExistsError(dest)
    dump(result,dest)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ["artifact","data","out"]: p.add_argument("--"+field,required=True)
    a=p.parse_args(); diagnostics(a.artifact,a.data,a.out)
if __name__=="__main__": main()
