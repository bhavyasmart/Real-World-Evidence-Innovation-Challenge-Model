"""Development split creation, locked fitting, inference and evaluation."""
import argparse
import itertools
import json
import os
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from .core import (KEYS, dump, digest, read, primary, verify_keys, load_development, split_calibration,
                   fit_preprocessor, transform, fit_logistic, linear, calibrate, probability, metrics)

def write_table(df,path):
    df.to_csv(path,index=False)

def prepare(a):
    df=primary(load_development(a.processed))
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    dates=pd.to_datetime(df.index_date,errors="raise")
    if dates.isna().any(): raise ValueError("Missing index dates")
    horizon={"kidney":730,"cancer":30}[a.study]
    cutoff=dates.quantile(.8)
    # Gap guarantees that development labels mature before temporal evaluation starts.
    folds=[("temporal", dates+pd.to_timedelta(horizon,unit="D")<=cutoff, dates>cutoff)]
    sites=sorted(df.site_id.unique())
    if len(sites)>=2:
        folds += [(f"site_{i}",df.site_id!=s,df.site_id==s) for i,s in enumerate(sites)]
    status=[]
    for name,tr,te in folds:
        x,y=df.loc[tr],df.loc[te]
        if len(y)==0 or x.outcome.nunique()!=2 or x.outcome.value_counts().min()<4:
            status.append({"fold":name,"status":"skipped: insufficient data after split/embargo"})
            continue
        d=out/name; d.mkdir()
        write_table(x,d/"train.csv"); write_table(y,d/"test.csv")
        write_table(y.drop(columns=["outcome","in_primary"]),d/"score.csv")
        status.append({"fold":name,"train_n":len(x),"test_n":len(y),
                       "test_sites":sorted(map(str,y.site_id.unique()))})
    dump({"study":a.study,"source":a.source,"temporal_cutoff":str(cutoff),"horizon_days":horizon,
          "folds":status,"warning":"Development-only partitions; not official N3C evaluation."},out/"splits.json")

def fit(a):
    if not 0<a.calibration_fraction<.5 or a.epochs<1 or a.batch_size<1 or a.width<8 or a.lr<=0:
        raise ValueError("Invalid hyperparameters")
    rank,world,dev=0,1,None
    if a.model=="mlp":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        from . import neural
        rank,world,dev=neural.setup(a.device)
    elif int(os.environ.get("WORLD_SIZE","1"))>1:
        raise ValueError("Logistic baseline runs with one process, not torchrun")
    try:
        df=primary(read(a.train))
        registry=json.loads(Path(a.registry).read_text())
        if registry.get("study")!=a.study: raise ValueError("Registry study does not match requested study")
        tr,cal=split_calibration(df,a.calibration_fraction,a.seed)
        prep=fit_preprocessor(tr,registry["registry"])
        x,xc=transform(tr,prep),transform(cal,prep)
        y,yc=tr.outcome.to_numpy(),cal.outcome.to_numpy()
        out=Path(a.out)
        # Require a fresh directory; rank 0 owns all artifacts.
        if out.exists(): raise FileExistsError(f"Use a new artifact directory: {out}")
        if a.model=="mlp":
            if world>1: neural.dist.barrier()
            model,hist=neural.train(x,y,a,rank,world,dev)
        else:
            model=fit_logistic(x,y); hist=[]
        if rank==0:
            out.mkdir(parents=True,exist_ok=False)
            meta={"study":a.study,"source":a.source,"model":a.model,"preprocessor":prep,
                  "seed":a.seed,"n_train":len(tr),"n_calibration":len(cal),"threshold":.5,
                  "train_sha256":digest(a.train),"registry_sha256":digest(a.registry),
                  "settings":{k:v for k,v in vars(a).items() if k not in ["func","train","registry","out"]},
                  "versions":{"python":platform.python_version(),"numpy":np.__version__,
                              "pandas":pd.__version__,"sklearn":sklearn.__version__},
                  "world_size":world,"history":hist}
            if a.model=="mlp":
                meta["versions"]["torch"]=str(neural.torch.__version__)
                meta["architecture"]={"d":x.shape[1],"width":a.width}
                weights=out/"weights.pt"
                neural.torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},weights)
                meta["weights_sha256"]=digest(weights)
                z=neural.logits(model,xc,dev)
            else:
                meta["linear"]=model
                z=linear(xc,model)
            meta["calibration"]=calibrate(z,yc)
            dump(meta,out/"artifact.json")
            print("Saved locked artifact:",out,flush=True)
        if world>1: neural.dist.barrier()
    finally:
        if a.model=="mlp" and world>1: neural.dist.destroy_process_group()

def predict(a):
    path=Path(a.artifact); meta=json.loads((path/"artifact.json").read_text())
    df=read(a.data); verify_keys(df)
    if not len(df): raise ValueError("No prediction rows")
    x=transform(df,meta["preprocessor"])
    if meta["model"]=="mlp":
        from . import neural
        if a.device=="cuda" and not neural.torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
        dev=neural.torch.device("cuda" if a.device=="cuda" else "cpu")
        w=path/"weights.pt"
        if digest(w)!=meta["weights_sha256"]: raise ValueError("Weights checksum mismatch")
        m=neural.RiskNet(**meta["architecture"]).to(dev)
        m.load_state_dict(neural.torch.load(w,map_location=dev,weights_only=True))
        z=neural.logits(m,x,dev)
    else:
        z=linear(x,meta["linear"])
    p=probability(z,meta["calibration"])
    if not np.isfinite(p).all(): raise ValueError("Nonfinite prediction")
    result=df[KEYS].assign(probability=p, artifact_sha256=digest(path/"artifact.json"))
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    write_table(result,out)

def evaluate(a):
    meta_path=Path(a.artifact)/"artifact.json"
    meta=json.loads(meta_path.read_text())
    d=primary(read(a.labels)); p=read(a.predictions); verify_keys(p)
    if not p.artifact_sha256.eq(digest(meta_path)).all(): raise ValueError("Prediction artifact mismatch")
    d=d.merge(p[KEYS+["probability"]],on=KEYS,validate="one_to_one",how="left")
    if d.probability.isna().any() or not d.probability.between(0,1).all(): raise ValueError("Missing or invalid predictions")
    def calc(x):
        return metrics(x.outcome,x.probability,meta["threshold"],a.min_n)
    sites=sorted(d.site_id.unique())
    res={"study":meta["study"],"training_source":meta["source"],"evaluation_source":a.source,
         "artifact_sha256":digest(meta_path),"overall":calc(d),
         "sites":[{"site":str(s),**calc(d[d.site_id==s])} for s in sites],"subgroups":[],"pooled":[]}
    for field in ["sex_female","age"]:
        if field not in d: continue
        g=d[field] if field=="sex_female" else pd.cut(d[field],[-np.inf,40,65,np.inf],labels=["<40","40-64","65+"],right=False)
        for label,x in d.groupby(g,observed=True):
            res["subgroups"].append({"field":field,"group":str(label),**calc(x)})
    # Prespecified lexicographic subsets, capped per pool size; official tenants remain evaluator-defined.
    for size in range(2,len(sites)+1):
        for subset in itertools.islice(itertools.combinations(sites,size),20):
            res["pooled"].append({"sites":list(map(str,subset)),**calc(d[d.site_id.isin(subset)])})
    valid=[r["auroc"] for r in res["sites"] if "auroc" in r]
    res["site_auroc_range"]=max(valid)-min(valid) if len(valid)>1 else None
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    dump(res,out)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    subs=ap.add_subparsers(dest="command",required=True)
    def sub(name,fn,fields):
        p=subs.add_parser(name); p.set_defaults(func=fn)
        for f in fields: p.add_argument("--"+f,required=True)
        return p
    p=sub("prepare",prepare,["processed","out"]); p.add_argument("--study",required=True,choices=["kidney","cancer"])
    p.add_argument("--source",choices=["synthetic","real-development"],required=True)
    p=sub("fit",fit,["train","registry","out"])
    p.add_argument("--study",required=True,choices=["kidney","cancer"]); p.add_argument("--source",required=True,choices=["synthetic","real-development","enclave-training"])
    p.add_argument("--model",choices=["mlp","logistic"],default="mlp"); p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--precision",choices=["bf16","fp32"],default="bf16"); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=30); p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--width",type=int,default=128); p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--calibration-fraction",type=float,default=.2)
    p=sub("predict",predict,["artifact","data","out"]); p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p=sub("evaluate",evaluate,["artifact","labels","predictions","out"]); p.add_argument("--source",required=True,choices=["synthetic","real-development","enclave-evaluation"])
    p.add_argument("--min-n",type=int,default=20)
    a=ap.parse_args(); a.func(a)

if __name__=="__main__": main()
