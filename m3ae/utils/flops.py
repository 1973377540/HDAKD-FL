# tools/flops.py
import torch
from fvcore.nn import FlopCountAnalysis

@torch.no_grad()
def compute_flops(model, batch, device="cuda"):
    model.eval()
    model = model.to(device)

    # ★★★ 关键修复：batch 全部搬到 device ★★★
    def move_to_device(x):
        if torch.is_tensor(x):
            return x.to(device)
        elif isinstance(x, dict):
            return {k: move_to_device(v) for k, v in x.items()}
        elif isinstance(x, (list, tuple)):
            return type(x)(move_to_device(v) for v in x)
        else:
            return x

    batch = move_to_device(batch)
    # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★

    flops = FlopCountAnalysis(model, batch)
    total_flops = flops.total()
    flops_by_module = flops.by_module()

    return total_flops, flops_by_module
