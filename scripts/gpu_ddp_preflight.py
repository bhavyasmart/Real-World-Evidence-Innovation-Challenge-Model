"""Run with torchrun --standalone --nproc-per-node=2 to check DDP collectives."""
import os
import torch
import torch.distributed as dist
local=int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
dist.init_process_group("nccl")
try:
    x=torch.tensor([float(dist.get_rank()+1)],device=f"cuda:{local}")
    dist.all_reduce(x)
    expected=dist.get_world_size()*(dist.get_world_size()+1)/2
    if x.item()!=expected:raise RuntimeError("NCCL reduction mismatch")
    print(f"GPU {local}: NCCL all-reduce PASS ({x.item()})",flush=True)
finally:
    dist.destroy_process_group()
