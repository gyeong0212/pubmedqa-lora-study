"""v11 비교용 순수 PyTorch LoRA."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class DirectLoRALinear(nn.Module):
    """base(x) + alpha/r * B(A(dropout(x)))."""

    def __init__(self, base, rank=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

        # v11의 PEFT 기본 초기화와 같지만 PyTorch로 직접 구현한다.
        self.A = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device)
        )
        self.B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        original = self.base(x)
        lora = F.linear(self.dropout(x.float()), self.A)
        lora = F.linear(lora, self.B)
        return original + (self.scaling * lora).to(original.dtype)


def attach_lora(model, rank=16, alpha=32, dropout=0.05):
    """28개 블록의 q_proj, v_proj, o_proj에 LoRA를 붙인다."""

    model.requires_grad_(False)
    for block in model.model.layers:
        attention = block.self_attn
        for name in ("q_proj", "v_proj", "o_proj"):
            setattr(
                attention,
                name,
                DirectLoRALinear(
                    getattr(attention, name), rank, alpha, dropout
                ),
            )
    return model


def verify_lora(model):
    modules = [m for m in model.modules() if isinstance(m, DirectLoRALinear)]
    trainable = {
        name: p for name, p in model.named_parameters() if p.requires_grad
    }
    count = sum(p.numel() for p in trainable.values())

    assert len(model.model.layers) == 28
    assert len(modules) == 84  # 28 blocks * (q, v, o)
    assert count == 3_555_328
    assert all(name.endswith(".A") or name.endswith(".B") for name in trainable)
    return count


def save_lora(model, path):
    state = {
        name: p.detach().cpu()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    torch.save(state, path)


def load_lora(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(parameters[name].device))
