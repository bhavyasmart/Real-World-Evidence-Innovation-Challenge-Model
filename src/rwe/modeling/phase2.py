"""Sealed-artifact release and evaluation-only commands for an isolated tenant.

Local interface proposal, not an official N3C integration. Operator must register
the expected manifest digest externally; hashes alone are not authentication.
"""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace
from .core import digest,dump
from .cli import predict,evaluate

def runtime_hash():
    root=Path(__file__).parent
    h=hashlib.sha256()
    for file in sorted(root.glob("*.py")):
        h.update(file.name.encode()); h.update(file.read_bytes())
    return h.hexdigest()

def seal(artifact,out):
    a=Path(artifact); dest=Path(out)
    m=json.loads((a/"artifact.json").read_text())
    files=["artifact.json"]
    if m["model"] in ["mlp","residual"]:
        if digest(a/"weights.pt")!=m["weights_sha256"]:raise ValueError("Corrupt model weights")
        files.append("weights.pt")
    elif m["model"]!="logistic":raise ValueError("Unknown model family")
    dest.mkdir(parents=True,exist_ok=False)
    for f in files:copyfile(a/f,dest/f)
    manifest={"schema":"rwe-release-v1","study":m["study"],"model":m["model"],"source":m["source"],
              "runtime_sha256":runtime_hash(),"files":{f:digest(dest/f) for f in files},
              "warning":"Integrity manifest, not NIH approval or proof of clinical validity."}
    dump(manifest,dest/"release.json")
    value=digest(dest/"release.json")
    print("REGISTER THIS MANIFEST SHA256:",value)
    return value

def verify(release,expected):
    r=Path(release)
    if digest(r/"release.json")!=expected:raise ValueError("Release manifest does not match registered digest")
    m=json.loads((r/"release.json").read_text())
    if m["schema"]!="rwe-release-v1" or m["runtime_sha256"]!=runtime_hash():
        raise ValueError("Runtime or release schema mismatch")
    model=m["model"]
    required={"artifact.json","weights.pt"} if model in ["mlp","residual"] else {"artifact.json"}
    if set(m["files"])!=required:raise ValueError("Unexpected artifact files")
    for name,sha in m["files"].items():
        p=r/name
        if p.is_symlink() or digest(p)!=sha:raise ValueError("Release content mismatch: "+name)
    artifact=json.loads((r/"artifact.json").read_text())
    if any(m[k]!=artifact[k] for k in ["study","model","source"]):raise ValueError("Manifest metadata mismatch")
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("seal");a.add_argument("--artifact",required=True);a.add_argument("--out",required=True)
    for cmd in ["verify","score","assess"]:
        a=s.add_parser(cmd);a.add_argument("--release",required=True);a.add_argument("--expected-sha256",required=True)
        if cmd=="score":
            a.add_argument("--data",required=True);a.add_argument("--out",required=True)
            a.add_argument("--device",choices=["cpu","cuda"],default="cpu")
        if cmd=="assess":
            for f in ["labels","predictions","out"]:a.add_argument("--"+f,required=True)
            a.add_argument("--source",required=True,choices=["synthetic","real-development","enclave-evaluation"])
            a.add_argument("--pool-plan");a.add_argument("--bootstrap",type=int,default=200)
    a=p.parse_args()
    if a.cmd=="seal":seal(a.artifact,a.out);return
    meta=verify(a.release,a.expected_sha256)
    if a.cmd=="score":
        predict(SimpleNamespace(artifact=a.release,data=a.data,out=a.out,device=a.device))
    if a.cmd=="assess":
        expected_source={"synthetic":"synthetic","real-development":"real-development","enclave-training":"enclave-evaluation"}[meta["source"]]
        if a.source!=expected_source:raise ValueError("Training/evaluation provenance mismatch")
        evaluate(SimpleNamespace(artifact=a.release,labels=a.labels,predictions=a.predictions,out=a.out,
                                 source=a.source,pool_plan=a.pool_plan,bootstrap=a.bootstrap,min_n=20))
    verify(a.release,a.expected_sha256)
    print("Release verified; artifact unchanged.")
if __name__=="__main__": main()
