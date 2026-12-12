"""Optional extra anomaly signal: autoencoder on tile features, trained on discovery tiles
(anomalies are rare, so a Huber loss keeps them from dominating). Reconstruction error = unusualness."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config
from ..utils import get_logger, set_seed, write_json

log = get_logger()


class FeatAE(nn.Module):
    def __init__(self, d: int, bottleneck: int = 64, hidden: int = 512):
        super().__init__()
        self.cfg = dict(d=d, bottleneck=bottleneck, hidden=hidden)
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, bottleneck))
        self.dec = nn.Sequential(nn.Linear(bottleneck, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def _l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def load_features(run_dir: Path, backbone: str, discovery_only=True):
    import pandas as pd
    man = pd.read_parquet(run_dir / "inventory.parquet")
    man = man[man.ok & ((man.split == "discovery") if discovery_only else True)]
    arr = [np.load(run_dir / "features" / backbone / f"{s}.npz")["feat"] for s in man.slide_id
           if (run_dir / "features" / backbone / f"{s}.npz").exists()]
    return _l2(np.concatenate(arr).astype(np.float32))


def train_ae(run_dir: str | Path, cfg: Config, backbone: str, epochs: int = 30, batch_size: int = 512, lr: float = 1e-3) -> Path:
    run_dir = Path(run_dir)
    set_seed(cfg.runtime.seed)
    X = load_features(run_dir, backbone)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = torch.from_numpy((X - mu) / sd)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = FeatAE(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    n_val = max(1, len(Xn) // 20)
    perm = torch.randperm(len(Xn), generator=torch.Generator().manual_seed(cfg.runtime.seed))
    val, tr = Xn[perm[:n_val]].to(dev), Xn[perm[n_val:]]
    hist = []
    for ep in range(epochs):
        m.train(); p = torch.randperm(len(tr)); tl = []
        for i in range(0, len(tr), batch_size):
            xb = tr[p[i:i + batch_size]].to(dev)
            loss = F.huber_loss(m(xb), xb)
            opt.zero_grad(); loss.backward(); opt.step(); tl.append(float(loss))
        m.eval()
        with torch.no_grad():
            vl = float(F.huber_loss(m(val), val))
        hist.append(dict(epoch=ep + 1, train=float(np.mean(tl)), val=vl))
        log.info("ae epoch %d train %.4f val %.4f", ep + 1, hist[-1]["train"], vl)
    out = run_dir / "models" / f"ae_{backbone}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save(dict(state=m.state_dict(), cfg=m.cfg, mu=mu, sd=sd), out)
    write_json(hist, run_dir / "models" / f"ae_{backbone}_metrics.json")
    return out


@torch.no_grad()
def ae_scores(path: str, feats: np.ndarray, batch: int = 4096) -> np.ndarray:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FeatAE(**ck["cfg"]); m.load_state_dict(ck["state"]); m.eval()
    X = torch.from_numpy((_l2(feats.astype(np.float32)) - ck["mu"]) / ck["sd"])
    return np.concatenate([((m(X[i:i + batch]) - X[i:i + batch]) ** 2).mean(1).numpy() for i in range(0, len(X), batch)])
