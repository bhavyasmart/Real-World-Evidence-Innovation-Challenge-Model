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

class ResidualBlock(nn.Module):
    def __init__(self,width,dropout):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),
                               nn.Dropout(dropout),nn.Linear(width*2,width),nn.Dropout(dropout))
    def forward(self,x):
        return x+self.net(x)

class ResidualRiskNet(nn.Module):
    """Deep tabular residual network, not a language model."""
    def __init__(self,d,width=512,depth=6,dropout=.15):
        super().__init__()
        self.in_proj=nn.Linear(d,width)
        self.blocks=nn.Sequential(*[ResidualBlock(width,dropout) for _ in range(depth)])
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
    def forward(self,x):
        return self.head(self.blocks(self.in_proj(x))).squeeze(-1)

def create_model(kind,arch):
    return ResidualRiskNet(**arch) if kind=="residual" else RiskNet(**arch)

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

def train(x,y,args,rank,world,dev,arch,xv=None,yv=None,site_v=None,mask_specs=None):
    random.seed(args.seed+rank); np.random.seed(args.seed+rank); torch.manual_seed(args.seed)
    if dev.type=="cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    m=create_model(args.model,arch).to(dev)
    # LayerNorm/no running statistics: all ranks use identical trained parameters.
    model=DDP(m,device_ids=[dev.index] if dev.type=="cuda" else None) if world>1 else m
    torch.manual_seed(args.seed+rank)
    ds=TensorDataset(torch.from_numpy(x),torch.tensor(y,dtype=torch.float32))
    sampler=DistributedSampler(ds,num_replicas=world,rank=rank,shuffle=True,seed=args.seed) if world>1 else None
    dl=DataLoader(ds,batch_size=args.batch_size,sampler=sampler,shuffle=sampler is None,
                  generator=torch.Generator().manual_seed(args.seed+rank),pin_memory=dev.type=="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
    amp=dev.type=="cuda" and args.precision=="bf16"
    if amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported; use --precision fp32")
    hist=[]
    best=float("inf"); best_state=None; stale=0
    specs=mask_specs or []
    mask_cols=torch.tensor([i for i,_ in specs],device=dev,dtype=torch.long)
    mask_values=torch.tensor([v for _,v in specs],device=dev,dtype=torch.float32)
    for ep in range(args.epochs):
        if sampler: sampler.set_epoch(ep)
        model.train()
        sums=torch.zeros(2,device=dev,dtype=torch.float64)
        for xb,yb in dl:
            xb,yb=xb.to(dev,non_blocking=True),yb.to(dev,non_blocking=True)
            # Train-only elective-lab masking simulates imperfect capture. Never perturb validation.
            if len(specs) and args.mask_rate>0:
                xb=xb.clone()
                mask=torch.rand((len(xb),len(specs)),device=dev)<args.mask_rate
                xb[:,mask_cols]=torch.where(mask,mask_values,xb[:,mask_cols])
                xb[:,mask_cols+1]=torch.where(mask,1.,xb[:,mask_cols+1])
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
        # Rank zero evaluates held-out TRAINING-tenant validation only. All ranks
        # synchronize early-stop decisions, so no collective gets left behind.
        stop=torch.zeros(1,dtype=torch.int32,device=dev)
        if rank==0 and xv is not None:
            z=logits(m,xv,dev)
            p=1/(1+np.exp(-np.clip(z,-50,50)))
            brier=float(np.mean((p-yv)**2))
            bysite=[float(np.mean((p[site_v==s]-yv[site_v==s])**2)) for s in np.unique(site_v)]
            criterion=brier+args.site_penalty*max(0.,max(bysite)-brier)
            hist[-1].update(validation_brier=brier,worst_site_brier=max(bysite),selection_objective=criterion)
            if criterion<best-1e-6:
                best=criterion; stale=0
                best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
                hist[-1]["best"]=True
            else:
                stale+=1
            if stale>=args.patience: stop.fill_(1)
        if world>1: dist.broadcast(stop,src=0)
        if rank==0: print(hist[-1],flush=True)
        if stop.item(): break
    if rank==0 and best_state is not None: m.load_state_dict(best_state)
    return m,hist
