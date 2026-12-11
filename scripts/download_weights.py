"""Download the open-licence pathology backbones into a folder (run at image build time).
Both are gated on Hugging Face: accept the terms on each model page and set HF_TOKEN first.
Verify each hub id and licence on its model card in Stage A (the project plan requires this)."""
import argparse
import os

from huggingface_hub import snapshot_download

MODELS = {"h-optimus-0": "bioptimus/H-optimus-0", "prov-gigapath": "prov-gigapath/prov-gigapath"}

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/models")
ap.add_argument("--only", nargs="*")
a = ap.parse_args()
for name, repo in MODELS.items():
    if a.only and name not in a.only:
        continue
    try:
        path = snapshot_download(repo, local_dir=os.path.join(a.out, name), token=os.environ.get("HF_TOKEN") or None)
        print("ok", name, path)
    except Exception as e:  # keep the build going; mount /models at run time instead
        print("WARNING could not download", name, "->", str(e)[:200])
