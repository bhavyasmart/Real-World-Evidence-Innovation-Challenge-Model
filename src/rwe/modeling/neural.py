"""Single-process CPU/GPU or torchrun DDP; no network or external model weights."""
import os
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

class RiskNet(nn.Module):
    def __init__(self, d, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d,width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(.15),
                                 nn.Linear(width,width//2), nn.LayerNorm(width//2), nn.GELU(),
                                 nn.Dropout(.1), nn.Linear(width//2,1))
    def forward(self,x):
        return self.net(x).squeeze(-1)

def setup(device):
    rank, world, local = (int(os.environ.get(k,default)) for k,default in
                          [("RANK",0),("WORLD_SIZE",1),("LOCAL_RANK",0)])
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available() or local >= torch.cuda.device_count():
            raise RuntimeError("Requested GPU unavailable; run GPU preflight")
        torch.cuda.set_device(local)
        dev = torch.device("cuda",local)
    else:
        dev = torch.device("cpu")
    if world>1:
        dist.init_process_group("nccl" if dev.type=="cuda" else "gloo")
    return rank,world,dev

def logits(model,x,device,batch=4096):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(x[i:i+batch]).to(device)).float().cpu().numpy()
                               for i in range(0,len(x),batch)])

def train(x,y,args, rank,world,dev):
    random.seed(args.seed+rank); np.random.seed(args.seed+rank); torch.manual_seed(args.seed)
    if dev.type=="cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    m=RiskNet(x.shape[1],args.width).to(dev)
    # LayerNorm/no running statistics: all ranks use identical trained parameters.
    model=DDP(m,device_ids=[dev.index] if dev.type=="cuda" else None) if world>1 else m
    torch.manual_seed(args.seed+rank)
    ds=TensorDataset(torch.from_numpy(x),torch.tensor(y,dtype=torch.float32))
    sampler=DistributedSampler(ds,num_replicas=world,rank=rank,shuffle=True,seed=args.seed) if world>1 else None
    dl=DataLoader(ds,batch_size=args.batch_size,sampler=sampler,shuffle=sampler is None,
                  generator=torch.Generator().manual_seed(args.seed+rank),pin_memory=dev.type=="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
    amp=dev.type=="cuda" and args.precision=="bf16"
    if amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported; use --precision fp32")
    hist=[]
    for ep in range(args.epochs):
        if sampler: sampler.set_epoch(ep)
        model.train()
        sums=torch.zeros(2,device=dev,dtype=torch.float64)
        for xb,yb in dl:
            xb,yb=xb.to(dev,non_blocking=True),yb.to(dev,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=amp):
                pred=model(xb)
                loss=nn.functional.binary_cross_entropy_with_logits(pred.float(),yb)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            sums += torch.tensor([loss.detach().item()*len(yb),len(yb)],device=dev,dtype=torch.float64)
        scheduler.step()
        if world>1: dist.all_reduce(sums)
        hist.append({"epoch":ep+1,"training_loss":float(sums[0]/sums[1])})
        if rank==0: print(hist[-1],flush=True)
    return m,hist
