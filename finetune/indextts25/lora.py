import torch
from torch import nn

class LoRAConv1D(nn.Module):
    """LoRA wrapper for HF transformers Conv1D (weight shape [nx, nf], y = x @ w + b)."""
    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        self.base = base
        nx, nf = base.weight.shape  # [in, out]
        dev = base.weight.device
        self.lora_A = nn.Parameter((torch.randn(nx, rank) * 0.01).to(dev))
        self.lora_B = nn.Parameter(torch.zeros(rank, nf).to(dev))
        self.scale = alpha / rank
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A @ self.lora_B) * self.scale

def attach_lora(model, rank=16, alpha=32):
    """Attach LoRA to all attention/mlp Conv1Ds in the GPT transformer stack."""
    count = 0
    for name, module in model.gpt.named_modules():
        short = name.split('.')[-1]
        if short in ('c_attn', 'c_proj', 'c_fc') and hasattr(module, 'weight') and module.weight.dim() == 2:
            parent_name = '.'.join(name.split('.')[:-1])
            parent = model.gpt
            for part in parent_name.split('.'):
                parent = getattr(parent, part) if part else parent
            setattr(parent, short, LoRAConv1D(module, rank, alpha))
            count += 1
    return count

def lora_state_dict(model):
    out = {}
    for name, p in model.named_parameters():
        if 'lora_' in name:
            out[name] = p.detach().cpu()
    return out

def load_lora(model, state):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in state:
                p.copy_(state[name].to(p.device).to(p.dtype))
