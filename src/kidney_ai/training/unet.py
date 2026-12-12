"""Kidney structure segmentation (0 background, 1 glomerulus, 2 tubule, 3 vessel, 4 interstitium)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config
from ..utils import get_logger, set_seed, stable_hash01, write_json
from .datasets import augment, holdout_ids, load_pairs

log = get_logger()


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, n_classes: int = 5, base: int = 32, depth: int = 4):
        super().__init__()
        self.n_classes, self.base, self.depth = n_classes, base, depth
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([_block(3 if i == 0 else ch[i - 1], ch[i]) for i in range(depth + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([_block(ch[i] * 2, ch[i]) for i in range(depth)])
        self.head = nn.Conv2d(ch[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for i in reversed(range(self.depth)):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)


def load_unet(path: str, device: str | None = None):
    ck = torch.load(path, map_location="cpu")
    m = UNet(**ck["arch"])
    m.load_state_dict(ck["state"])
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return m.eval().to(dev), dev


def dice_loss(logits, target, n):
    p = torch.softmax(logits, 1)
    oh = F.one_hot(target, n).permute(0, 3, 1, 2).float()
    inter, den = (p * oh).sum((0, 2, 3)), (p + oh).sum((0, 2, 3))
    return 1 - ((2 * inter + 1) / (den + 1)).mean()


@torch.no_grad()
def dice_per_class(logits, target, n):
    pred = logits.argmax(1)
    out = []
    for c in range(1, n):
        a, b = pred == c, target == c
        d = a.sum() + b.sum()
        out.append(float(2 * (a & b).sum() / d) if d > 0 else np.nan)
    return out


def _batch(items, rng, crop, dev):
    xs, ys = [], []
    for img, mask, _ in items:
        h, w = mask.shape
        y0, x0 = int(rng.integers(0, max(1, h - crop + 1))), int(rng.integers(0, max(1, w - crop + 1)))
        im, mk = img[y0:y0 + crop, x0:x0 + crop], mask[y0:y0 + crop, x0:x0 + crop]
        k = int(rng.integers(4))
        im = augment(np.rot90(im, k), rng, 0.15)
        mk = np.rot90(mk, k)
        xs.append(im); ys.append(np.ascontiguousarray(mk))
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float().div(255).to(dev)
    return x, torch.from_numpy(np.stack(ys)).long().to(dev)


def train_unet(masks_dir: str | Path, run_dir: str | Path, cfg: Config, epochs: int = 60, batch_size: int = 8,
               lr: float = 3e-4, crop: int = 256, steps_per_epoch: int = 100, patience: int = 12, base: int = 32) -> Path:
    run_dir = Path(run_dir)
    out = run_dir / "models"
    out.mkdir(exist_ok=True)
    set_seed(cfg.runtime.seed)
    rng = np.random.default_rng(cfg.runtime.seed)
    pairs = load_pairs(masks_dir, exclude_patients=holdout_ids(run_dir))          # held-out patients never used
    val = [p for p in pairs if stable_hash01(p[2], cfg.runtime.seed) < 0.2] or pairs[:1]
    train = [p for p in pairs if p not in val] or pairs
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(5, base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    best, bad, start, hist = -1.0, 0, 0, []
    last = out / "unet_last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["state"]); opt.load_state_dict(ck["opt"])
        best, bad, start, hist = ck["best"], ck["bad"], ck["epoch"], ck["hist"]
        log.info("resuming U-Net at epoch %d", start)
    arch = dict(n_classes=5, base=base, depth=4)
    for ep in range(start, epochs):
        model.train(); tl = []
        for _ in range(steps_per_epoch):
            x, y = _batch([train[i] for i in rng.integers(0, len(train), batch_size)], rng, crop, dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                lg = model(x)
                loss = F.cross_entropy(lg, y) + dice_loss(lg.float(), y, 5)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl.append(float(loss))
        sched.step()
        model.eval(); ds = []
        with torch.no_grad():
            for it in val:
                x, y = _batch([it], np.random.default_rng(0), crop, dev)
                ds.append(dice_per_class(model(x), y, 5))
        dice = float(np.nanmean(ds)) if ds else 0.0
        hist.append(dict(epoch=ep + 1, loss=float(np.mean(tl)), val_dice=dice))
        log.info("unet epoch %d loss %.4f val dice %.3f", ep + 1, hist[-1]["loss"], dice)
        if dice > best:
            best, bad = dice, 0
            torch.save(dict(state=model.state_dict(), arch=arch, val_dice=dice), out / "unet_best.pt")
        else:
            bad += 1
        torch.save(dict(state=model.state_dict(), opt=opt.state_dict(), best=best, bad=bad, epoch=ep + 1, hist=hist), last)
        if bad >= patience:
            log.info("early stop"); break
    write_json(dict(best_val_dice=best, history=hist, target=0.8), out / "unet_metrics.json")
    return out / "unet_best.pt"
