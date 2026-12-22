"""Launch exactly the approved training-tenant recipe, then optionally seal separately."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import os
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ["recipe","train","registry","out","source"]:p.add_argument("--"+field,required=True)
    a=p.parse_args()
    if a.source not in ["synthetic","real-development","enclave-training"]:p.error("Invalid source")
    r=json.loads(Path(a.recipe).read_text())
    world=int(r["world_size"])
    if world<1:raise ValueError("world_size must be positive")
    flags={"study":r["study"],"model":r["model"],"seed":r["seed"],"width":r["width"],
           "depth":r["depth"],"dropout":r["dropout"],"epochs":r["epochs"],"batch-size":r["batch_size_per_gpu"],
           "lr":r["learning_rate"],"weight-decay":r["weight_decay"],"patience":r["patience"],
           "calibration-fraction":r["calibration_fraction"],"validation-fraction":r["validation_fraction"],
           "mask-rate":r["mask_rate"],"site-penalty":r["site_penalty"],"precision":r["precision"],
           "device":"cuda" if r["model"] in ["residual","mlp"] else "cpu",
           "train":a.train,"registry":a.registry,"out":a.out,"source":a.source}
    if r["threshold"]!=.5:raise ValueError("This version supports only the fixed research threshold 0.5")
    if world>1 and r["model"]=="logistic":raise ValueError("Logistic model is single-process")
    cmd=([sys.executable,"-m","torch.distributed.run","--standalone","--nnodes=1","--nproc-per-node",str(world)]
          if world>1 else [sys.executable])
    cmd+=["-m","rwe.modeling.cli","fit"]
    for k,v in flags.items():cmd+=["--"+k,str(v)]
    subprocess.run(cmd,check=True,env={**os.environ,"CUBLAS_WORKSPACE_CONFIG":":4096:8"})
if __name__=="__main__":main()
