"""Run on the target workstation before launching torchrun."""
import torch
print("PyTorch:",torch.__version__,"CUDA build:",torch.version.cuda)
if torch.cuda.device_count()<2:
    raise SystemExit("Expected two visible GPUs; check NVIDIA driver and CUDA-enabled PyTorch")
for i in range(2):
    p=torch.cuda.get_device_properties(i)
    print(i,p.name,round(p.total_memory/2**30,2),"GiB",torch.cuda.get_device_capability(i))
    with torch.cuda.device(i):
        if not torch.cuda.is_bf16_supported(): raise SystemExit("BF16 not supported")
        x=torch.ones((1024,1024),device=f"cuda:{i}",dtype=torch.bfloat16)
        assert float((x@x)[0,0])==1024
print("Both GPUs passed BF16 matrix multiply. NCCL is exercised by torchrun.")
