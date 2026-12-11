"""Light fine-tuning of a pretrained pathology backbone: a small trainable head on frozen features,
trained contrastively so that the same tissue under different stain/scanner looks the same.
This directly attacks the batch effects the validation stage tests for."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config
from ..features.backbones import TorchBackbone
from ..utils import get_logger, set_seed, write_json
from .datasets import ReaderCache, augment, discovery_tiles

log = get_logger()


class Adapter(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 1024, out_dim: int = 512):
        super().__init__()
        self.cfg = dict(in_dim=in_dim, hidden=hidden, out_dim=out_dim)
        self.out_dim = out_dim
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


def load_adapter(path: str) -> Adapter:
    ck = torch.load(path, map_location="cpu")
    m = Adapter(**ck["cfg"])
    m.load_state_dict(ck["state"])
    return m


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    n = z1.size(0)
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = (z @ z.T) / temp
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), -1e9)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def train_adapter(run_dir: str | Path, cfg: Config, backbone: str, epochs: int = 5, steps_per_epoch: int = 300,
                  batch_size: int = 128, lr: float = 1e-3, out_dim: int = 512, temp: float = 0.1) -> Path:
    run_dir = Path(run_dir)
    out = run_dir / "models"
    out.mkdir(exist_ok=True)
    set_seed(cfg.runtime.seed)
    rng = np.random.default_rng(cfg.runtime.seed)
    tiles = discovery_tiles(run_dir, max_per_slide=400, seed=cfg.runtime.seed)
    bb = TorchBackbone(backbone, cfg.features.weights.get(backbone), None, cfg.features.device, cfg.features.fp16)
    head = Adapter(bb.dim, out_dim=out_dim).to(bb.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)
    ckpt, start, hist = out / f"adapter_{backbone}_last.pt", 0, []
    if ckpt.exists():                                           # resume
        ck = torch.load(ckpt, map_location=bb.device)
        head.load_state_dict(ck["state"]); opt.load_state_dict(ck["opt"]); start = ck["epoch"]; hist = ck["hist"]
        log.info("resuming adapter training at epoch %d", start)
    cache = ReaderCache()
    pool = ThreadPoolExecutor(max(2, cfg.runtime.workers))

    def read(i):
        r = tiles.iloc[i]
        return cache.get(r.path, cfg.data.assumed_mpp).read_tile(int(r.x), int(r.y), cfg.prepare.tile_size, cfg.prepare.target_mpp)

    for ep in range(start, epochs):
        losses, t0 = [], time.time()
        for _ in range(steps_per_epoch):
            idx = rng.choice(len(tiles), batch_size, replace=False)
            imgs = list(pool.map(read, idx))
            v1 = np.stack([augment(i, rng, 0.25) for i in imgs])
            v2 = np.stack([augment(i, rng, 0.25) for i in imgs])
            with torch.no_grad():
                f = torch.from_numpy(np.concatenate([bb.embed(v1), bb.embed(v2)])).to(bb.device)
            z = head(f)
            loss = nt_xent(z[:batch_size], z[batch_size:], temp)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            losses.append(float(loss))
        hist.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), seconds=round(time.time() - t0, 1)))
        log.info("adapter epoch %d/%d loss %.4f", ep + 1, epochs, hist[-1]["loss"])
        torch.save(dict(state=head.state_dict(), opt=opt.state_dict(), epoch=ep + 1, hist=hist, cfg=head.cfg), ckpt)
    final = out / f"adapter_{backbone}.pt"
    torch.save(dict(state=head.state_dict(), cfg=head.cfg), final)
    write_json(hist, out / f"adapter_{backbone}_metrics.json")
    log.info("saved %s - point features.adapter.%s at it to use it", final, backbone)
    return final
