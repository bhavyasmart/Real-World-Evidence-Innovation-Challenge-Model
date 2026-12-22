"""Development split creation, locked fitting, inference and evaluation."""
import argparse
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
    df=load_development(a.processed)
    primary(df)  # verify labels without using follow-up to determine partition eligibility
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
    from .stability import pool_sequences
    if a.holdout_site:
        hold=set(a.holdout_site)
        if not hold < set(sites) or len(hold)<2:
            raise ValueError("Specify at least two holdout sites and leave at least one training site")
        folds=[("fixed_pool",~df.site_id.isin(hold),df.site_id.isin(hold))]
    status=[]
    for name,tr,te in folds:
        x,y=df.loc[tr],df.loc[te]
        eligible=primary(x)
        if len(y)==0 or eligible.outcome.nunique()!=2 or eligible.outcome.value_counts().min()<4:
            status.append({"fold":name,"status":"skipped: insufficient data after split/embargo"})
            continue
        d=out/name; d.mkdir()
        write_table(x,d/"train.csv"); write_table(y,d/"test.csv")
        write_table(y.drop(columns=["outcome","in_primary","lost_to_followup","competing_death"]),d/"score.csv")
        if name=="fixed_pool":
            dump({"sequences":pool_sequences(y.site_id.unique())},d/"pool_plan.json")
        status.append({"fold":name,"train_n":len(x),"test_n":len(y),
                       "test_sites":sorted(map(str,y.site_id.unique()))})
    dump({"study":a.study,"source":a.source,"temporal_cutoff":str(cutoff),"horizon_days":horizon,
          "folds":status,"warning":"Development-only partitions; not official N3C evaluation."},out/"splits.json")

def export_tenant(a):
    """Export a single already-isolated tenant. No site selection or fit here."""
    folder=Path(a.processed)
    registry=json.loads((folder/"final_features.json").read_text())
    if registry.get("study")!=a.study: raise ValueError("Registry study mismatch")
    if a.role=="score":
        # Strict score export never reads cohort labels or follow-up metadata.
        df=read(folder/"features.parquet"); verify_keys(df)
        columns=KEYS+[f["name"] for f in registry["registry"]]
        df=df[columns]
    else:
        df=load_development(folder)
        primary(df)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    write_table(df,out)

def fit(a):
    if not 0<a.calibration_fraction<.5 or a.epochs<1 or a.batch_size<1 or a.width<8 or a.lr<=0:
        raise ValueError("Invalid hyperparameters")
    rank,world,dev=0,1,None
    if a.model in ["mlp","residual"]:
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
        validation=None
        if a.model=="residual":
            if not (0<a.validation_fraction<.5 and a.depth>=1 and a.patience>=1 and
                    0<=a.dropout<1 and 0<=a.mask_rate<1 and a.site_penalty>=0 and a.weight_decay>=0):
                raise ValueError("Invalid residual training settings")
            tr,validation=split_calibration(tr,a.validation_fraction,a.seed+1)
        prep=fit_preprocessor(tr,registry["registry"])
        x,xc=transform(tr,prep),transform(cal,prep)
        y,yc=tr.outcome.to_numpy(),cal.outcome.to_numpy()
        out=Path(a.out)
        # Require a fresh directory; rank 0 owns all artifacts.
        if out.exists(): raise FileExistsError(f"Use a new artifact directory: {out}")
        if a.model in ["mlp","residual"]:
            if world>1: neural.dist.barrier()
            arch={"d":x.shape[1],"width":a.width}
            if a.model=="residual": arch.update(depth=a.depth,dropout=a.dropout)
            xv=transform(validation,prep) if validation is not None else None
            yv=validation.outcome.to_numpy() if validation is not None else None
            site_v=validation.site_id.to_numpy() if validation is not None else None
            specs=[(2*i,float(np.clip((f["median"]-f["mean"])/f["scale"],-10,10))) for i,f in enumerate(prep)
                   if f.get("kind")=="continuous" and f["name"] not in ["age","index_egfr"]]
            model,hist=neural.train(x,y,a,rank,world,dev,arch,xv,yv,site_v,specs if a.model=="residual" else [])
        else:
            model=fit_logistic(x,y); hist=[]
        if rank==0:
            out.mkdir(parents=True,exist_ok=False)
            meta={"study":a.study,"source":a.source,"model":a.model,"preprocessor":prep,
                  "seed":a.seed,"n_train":len(tr),"n_calibration":len(cal),"n_validation":len(validation) if validation is not None else 0,"threshold":.5,
                  "train_sha256":digest(a.train),"registry_sha256":digest(a.registry),
                  "settings":{k:v for k,v in vars(a).items() if k not in ["func","train","registry","out"]},
                  "versions":{"python":platform.python_version(),"numpy":np.__version__,
                              "pandas":pd.__version__,"sklearn":sklearn.__version__},
                  "world_size":world,"history":hist}
            if a.model in ["mlp","residual"]:
                meta["versions"]["torch"]=str(neural.torch.__version__)
                meta["architecture"]=arch
                meta["parameters"]=sum(p.numel() for p in model.parameters())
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
        if a.model in ["mlp","residual"] and world>1: neural.dist.destroy_process_group()

def score(path, meta, df, device="cpu"):
    verify_keys(df)
    if not len(df): raise ValueError("No prediction rows")
    x=transform(df,meta["preprocessor"])
    if meta["model"] in ["mlp","residual"]:
        from . import neural
        if device=="cuda" and not neural.torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
        dev=neural.torch.device("cuda" if device=="cuda" else "cpu")
        w=path/"weights.pt"
        if digest(w)!=meta["weights_sha256"]: raise ValueError("Weights checksum mismatch")
        m=neural.create_model(meta["model"],meta["architecture"]).to(dev)
        m.load_state_dict(neural.torch.load(w,map_location=dev,weights_only=True))
        z=neural.logits(m,x,dev)
    else:
        z=linear(x,meta["linear"])
    p=probability(z,meta["calibration"])
    if not np.isfinite(p).all(): raise ValueError("Nonfinite prediction")
    return p

def predict(a):
    path=Path(a.artifact); meta=json.loads((path/"artifact.json").read_text())
    df=read(a.data)
    if {"outcome","in_primary","lost_to_followup","competing_death"} & set(df.columns):
        raise ValueError("Score input must be unlabeled; export score-only data")
    p=score(path,meta,df,a.device)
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
    from .stability import pool_sequences,validate_sequences,progression
    if a.min_n<20 or a.bootstrap<0: raise ValueError("Invalid evaluation settings")
    def calc(x,boot=0):
        return metrics(x.outcome,x.probability,meta["threshold"],a.min_n,boot,42)
    sites=sorted(d.site_id.unique())
    res={"study":meta["study"],"training_source":meta["source"],"evaluation_source":a.source,
         "artifact_sha256":digest(meta_path),"evaluation_labels_sha256":digest(a.labels),"overall":calc(d,a.bootstrap),
         "sites":[{"site":str(s),**calc(d[d.site_id==s],a.bootstrap)} for s in sites],"subgroups":[],
         "progressive_pools":[]}
    for field in ["gender_concept_id","sex_female","race_concept_id","ethnicity_concept_id","age","index_egfr"]:
        if field not in d: continue
        if field=="age":
            g=pd.cut(d[field],[-np.inf,40,65,np.inf],labels=["<40","40-64","65+"],right=False)
        elif field=="index_egfr":
            g=pd.cut(d[field],[-np.inf,30,45,60,np.inf],labels=["<30","30-44","45-59","60+"],right=False)
        else: g=d[field]
        g=g.astype("string").fillna("unknown")
        for label,x in d.groupby(g,observed=True):
            res["subgroups"].append({"field":field,"group":str(label),**calc(x)})
    if len(sites)>1:
        seq=validate_sequences(json.loads(Path(a.pool_plan).read_text())["sequences"],sites) if a.pool_plan else pool_sequences(sites)
        res["pool_plan_source"]="operator-supplied" if a.pool_plan else "fixed local algorithm, not NIH plan"
        res["progressive_pools"]=progression(d,seq,calc)
    elif a.pool_plan: raise ValueError("Pool plan requires multiple evaluation sites")
    res["pool_summary"]=[]
    stages_by_size={}
    for permutation in res["progressive_pools"]:
        for stage in permutation["stages"]:
            stages_by_size.setdefault(len(stage["sites"]),[]).append(stage)
    for size,stages in sorted(stages_by_size.items()):
        entry={"sites":size,"permutation_stages":len(stages)}
        for key in ["auroc","auprc","brier","ece_10"]:
            values=[i["metrics"][key] for i in stages if key in i["metrics"]]
            deltas=[i["change_vs_initial_pool"][key] for i in stages if key in i["change_vs_initial_pool"]]
            if values:entry[key]={"mean":float(np.mean(values)),"min":min(values),"max":max(values)}
            if deltas:entry[key+"_delta"]={"min":min(deltas),"max":max(deltas)}
        res["pool_summary"].append(entry)
    res["site_metric_ranges"]={}
    for key in ["auroc","auprc","brier","ece_10","calibration_slope","calibration_intercept"]:
        valid=[r[key] for r in res["sites"] if key in r]
        res["site_metric_ranges"][key]=max(valid)-min(valid) if len(valid)>1 else None
    raw=read(a.labels)
    res["ascertainment"]=[{"site":str(s),"index_eligible":len(g),"primary":int(g.in_primary.eq(True).sum()),
                          "lost":int(g.lost_to_followup.sum()) if "lost_to_followup" in g else None,
                          "competing_death":int(g.competing_death.sum()) if "competing_death" in g else None}
                         for s,g in raw.groupby("site_id")]
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    dump(res,out)

def stress(a):
    from .stability import stress_scenarios
    path=Path(a.artifact); meta=json.loads((path/"artifact.json").read_text())
    df=read(a.data); labels=primary(read(a.labels))
    if meta["source"]=="enclave-training":
        raise ValueError("Do not use official enclave artifacts for local stress tests")
    def run(data):
        p=data[KEYS].assign(probability=score(path,meta,data))
        d=labels.merge(p,on=KEYS,validate="one_to_one",how="left")
        if d.probability.isna().any(): raise ValueError("Missing stress predictions")
        return metrics(d.outcome,d.probability,meta["threshold"]),p.probability.to_numpy()
    base,p=run(df)
    scenarios=[]
    for name,changed in stress_scenarios(df,meta["preprocessor"]):
        m,q=run(changed)
        scenarios.append({"scenario":name,"metrics":m,"mean_absolute_prediction_change":float(np.abs(p-q).mean()),
                          "delta":{k:m[k]-base[k] for k in ["auroc","auprc","brier","ece_10"] if k in m and k in base}})
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    dump({"source":a.source,"warning":"Artificial perturbation, not real cross-site evidence",
          "artifact_sha256":digest(path/"artifact.json"),"baseline":base,"scenarios":scenarios},out)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    subs=ap.add_subparsers(dest="command",required=True)
    def sub(name,fn,fields):
        p=subs.add_parser(name); p.set_defaults(func=fn)
        for f in fields: p.add_argument("--"+f,required=True)
        return p
    p=sub("prepare",prepare,["processed","out"]); p.add_argument("--study",required=True,choices=["kidney","cancer"])
    p.add_argument("--source",choices=["synthetic","real-development"],required=True)
    p.add_argument("--holdout-site",action="append")
    p=sub("export-tenant",export_tenant,["processed","out"])
    p.add_argument("--study",required=True,choices=["kidney","cancer"])
    p.add_argument("--role",required=True,choices=["train","score","labels"])
    p=sub("fit",fit,["train","registry","out"])
    p.add_argument("--study",required=True,choices=["kidney","cancer"]); p.add_argument("--source",required=True,choices=["synthetic","real-development","enclave-training"])
    p.add_argument("--model",choices=["mlp","residual","logistic"],default="mlp"); p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--precision",choices=["bf16","fp32"],default="bf16"); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=30); p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--width",type=int,default=128); p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--calibration-fraction",type=float,default=.2)
    p.add_argument("--depth",type=int,default=6); p.add_argument("--dropout",type=float,default=.15)
    p.add_argument("--weight-decay",type=float,default=.01); p.add_argument("--mask-rate",type=float,default=.12)
    p.add_argument("--validation-fraction",type=float,default=.2); p.add_argument("--patience",type=int,default=15)
    p.add_argument("--site-penalty",type=float,default=.25)
    p=sub("predict",predict,["artifact","data","out"]); p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p=sub("evaluate",evaluate,["artifact","labels","predictions","out"]); p.add_argument("--source",required=True,choices=["synthetic","real-development","enclave-evaluation"])
    p.add_argument("--min-n",type=int,default=20); p.add_argument("--bootstrap",type=int,default=200)
    p.add_argument("--pool-plan")
    p=sub("stress",stress,["artifact","data","labels","out"]); p.add_argument("--source",required=True,choices=["synthetic","real-development"])
    a=ap.parse_args(); a.func(a)

if __name__=="__main__": main()
