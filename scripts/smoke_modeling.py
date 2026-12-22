"""Small artificial patient-level table; tests code, not clinical performance."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from rwe.modeling.core import fit_preprocessor, transform, split_calibration

def main():
    rng=np.random.default_rng(19)
    n=600
    d=pd.DataFrame({"person_id":np.arange(n)+10**16,"site_id":np.repeat(["A","B","C"],n//3),
                    "in_primary":True,"age":rng.normal(60,12,n),"lab":rng.normal(0,1,n),
                    "sex_female":rng.integers(0,2,n)})
    d["outcome"]=(rng.random(n)<1/(1+np.exp(-d.lab))).astype(int)
    d.loc[rng.choice(n,60,replace=False),"lab"]=np.nan
    d["test_only"]=np.where(d.site_id=="C",1.,np.nan)
    registry=[{"name":k,"kind":"continuous","core":k=="age"} for k in ["age","lab","test_only"]]
    tr,te=d[d.site_id!="C"],d[d.site_id=="C"]
    fit,cal=split_calibration(tr,.2,42)
    assert not set(fit.person_id)&set(cal.person_id)
    prep=fit_preprocessor(fit,registry)
    assert "test_only" not in [x["name"] for x in prep]
    assert np.isfinite(transform(te,prep)).all()
    with tempfile.TemporaryDirectory() as td:
        p=Path(td); tr.to_csv(p/"train.csv",index=False); te.to_csv(p/"labels.csv",index=False)
        te.drop(columns=["outcome","in_primary"]).to_csv(p/"score.csv",index=False)
        (p/"registry.json").write_text(json.dumps({"study":"kidney","registry":registry}))
        base=[sys.executable,"-m","rwe.modeling.cli"]
        def run(args): subprocess.run(base+args,check=True)
        run(["fit","--study","kidney","--source","synthetic","--model","logistic","--train",str(p/"train.csv"),"--registry",str(p/"registry.json"),"--out",str(p/"artifact")])
        run(["predict","--artifact",str(p/"artifact"),"--data",str(p/"score.csv"),"--out",str(p/"pred.csv")])
        run(["evaluate","--artifact",str(p/"artifact"),"--labels",str(p/"labels.csv"),"--predictions",str(p/"pred.csv"),"--source","synthetic","--out",str(p/"metrics.json")])
        run(["predict","--artifact",str(p/"artifact"),"--data",str(p/"score.csv"),"--out",str(p/"repeat.csv")])
        assert (p/"pred.csv").read_bytes()==(p/"repeat.csv").read_bytes()
        run(["stress","--artifact",str(p/"artifact"),"--data",str(p/"score.csv"),"--labels",str(p/"labels.csv"),"--source","synthetic","--out",str(p/"stress.json")])
        assert len(json.loads((p/"stress.json").read_text())["scenarios"])==5
        m=json.loads((p/"metrics.json").read_text())
        assert m["overall"]["n"]==200 and 0<=m["overall"]["auroc"]<=1
        assert m["evaluation_source"]=="synthetic"
        print("PASS: train-only feature selection, disjoint calibration, locked CPU fit, unlabeled scoring held-site metrics, repeated scoring and stress scenarios.")
    print("No clinical performance claim; artificial data only.")
if __name__=="__main__": main()
