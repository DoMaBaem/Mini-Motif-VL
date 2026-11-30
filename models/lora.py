"""Low-rank updates for the factorized Q, shared K/V, and output projections of GDLA."""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from models.vision import seeded_generator


@dataclass(frozen=True)
class LoRAConfig:
    rank: int
    alpha: float
    dropout: float
    targets: tuple[str, ...]

    def __post_init__(self):
        if (type(self.rank) is not int or self.rank <= 0 or self.alpha <= 0 or not math.isfinite(self.alpha)
                or self.dropout != 0 or self.targets != ("q_down", "q_up", "kv_down", "kv_up", "out")):
            raise ValueError("invalid GDLA LoRA rank, scale, dropout or Q/KV/output targets")


class LoRALinear(nn.Module):
    def __init__(self, base, config, seed, name):
        super().__init__()
        if not isinstance(base, nn.Linear) or base.bias is not None:
            raise ValueError(f"expected a bias-free GDLA projection: {name}")
        self.weight = base.weight
        self.scale = config.alpha / config.rank
        # Allocate and initialize on the CPU with a dedicated, per-projection RNG.
        a = torch.empty(config.rank, base.in_features, dtype=base.weight.dtype, device="cpu")
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=seeded_generator(seed, name))
        self.lora_a = nn.Parameter(a.to(base.weight.device))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, config.rank))
        self.register_buffer("inference_weight", None, persistent=False)

    @torch.no_grad()
    def merged_weight(self):
        with torch.autocast(device_type=self.weight.device.type, enabled=False):
            return self.weight + (self.lora_b.float() @ self.lora_a.float() * self.scale).to(self.weight.dtype)

    def train(self, mode=True):
        self.inference_weight = None
        return super().train(mode)

    def forward(self, x):
        if not self.training and not torch.is_grad_enabled():
            if self.inference_weight is None:
                self.inference_weight = self.merged_weight()
            return F.linear(x, self.inference_weight)
        return F.linear(x, self.weight) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


def attach_lora(language, config, seed):
    for index, block in enumerate(language.blocks):
        for name in config.targets:
            projection = getattr(block.attn, name)
            setattr(block.attn, name, LoRALinear(projection, config, seed, f"language.blocks.{index}.attn.{name}"))


def checkpoint_weights(model, merge_lora):
    state = model.state_dict()
    if not merge_lora:
        return {"model": state}
    # Native inference uses exactly the same merged linear projection as validation.
    # Preserve each original base tensor and both AdamW-optimized factors losslessly.
    unmerged = {}
    for path, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            weight = f"{path}.weight"
            unmerged[weight] = state[weight]
            for factor in ("lora_a", "lora_b"):
                key = f"{path}.{factor}"
                unmerged[key] = state.pop(key)
            state[weight] = layer.merged_weight()
    if not unmerged:
        raise ValueError("cannot export LoRA checkpoint without adapters")
    return {"model": state, "lora_unmerged": unmerged}
