"""CPU integration checks for V3; optional neural smoke on systems with PyTorch."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
from rwe.synthetic.scale import profiles
from rwe.modeling.core import digest

def main():
    rng=np.random.default_rng(42)
    n=1200; sites=np.repeat([f"site_{i:02d}" for i in range(6)],200)
    d=pd.DataFrame({"person_id":[f"P{i:06d}" for i in range(n)],"site_id":sites,"in_primary":True,
                    "age":rng.normal(60,10,n),"lab":rng.normal(0,1,n),"sex_female":rng.integers(0,2,n)})
    d["outcome"]=(rng.random(n)<1/(1+np.exp(-d.lab))).astype(int)
    assert len(list(profiles("kidney",8,42)))==8 and len(list(profiles("cancer",8,42)))==8
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        tr=d.iloc[:600]; te=d.iloc[600:]
        tr.to_csv(root/"train.csv",index=False)
        te.to_csv(root/"labels.csv",index=False)
        te.drop(columns=["outcome","in_primary"]).to_csv(root/"score.csv",index=False)
        (root/"registry.json").write_text(json.dumps({"study":"kidney","registry":[{"name":"lab","kind":"continuous"},{"name":"age","kind":"continuous","core":True}]}))
        def go(module,*args,fail=False):
            r=subprocess.run([sys.executable,"-m",module,*map(str,args)],capture_output=True,text=True)
            if (r.returncode!=0)!=fail:raise RuntimeError(r.stdout+r.stderr)
        cli="rwe.modeling.cli"; phase="rwe.modeling.phase2"
        go(cli,"fit","--study","kidney","--source","synthetic","--model","logistic","--train",root/"train.csv","--registry",root/"registry.json","--out",root/"model")
        go(phase,"seal","--artifact",root/"model","--out",root/"release")
        sha=digest(root/"release/release.json")
        go(phase,"score","--release",root/"release","--expected-sha256",sha,"--data",root/"score.csv","--out",root/"pred.csv")
        go(phase,"assess","--release",root/"release","--expected-sha256",sha,"--labels",root/"labels.csv","--predictions",root/"pred.csv","--source","synthetic","--bootstrap",10,"--out",root/"metrics.json")
        result=json.loads((root/"metrics.json").read_text())
        assert len(result["progressive_pools"])==6 and len(result["pool_summary"])==2
        go("rwe.modeling.diagnostics","--artifact",root/"model","--data",root/"score.csv","--out",root/"diagnostics.json")
        go("rwe.dashboard","build","--metrics",root/"metrics.json","--artifact",root/"model/artifact.json","--diagnostics",root/"diagnostics.json","--out",root/"dashboard")
        assert "RWE Research Console" in (root/"dashboard/index.html").read_text()
        assert "P000001" not in (root/"dashboard/index.html").read_text()
        # Reject tampering and mismatched provenance.
        with (root/"release/artifact.json").open("a") as f:f.write(" ")
        go(phase,"verify","--release",root/"release","--expected-sha256",sha,fail=True)
        print("PASS scaled profiles, frozen release score/assess, pooled evaluation, diagnostics, dashboard, tamper rejection")
        try:import torch
        except ImportError:
            print("SKIP residual PyTorch smoke (not installed)")
            return
        go(cli,"fit","--study","kidney","--source","synthetic","--model","residual","--device","cpu","--precision","fp32","--epochs",2,"--width",32,"--depth",2,"--train",root/"train.csv","--registry",root/"registry.json","--out",root/"residual")
        go(cli,"predict","--artifact",root/"residual","--data",root/"score.csv","--out",root/"residual_pred.csv")
        print("PASS residual CPU training and scoring")
if __name__=="__main__":main()
