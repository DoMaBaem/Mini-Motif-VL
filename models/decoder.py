"""Mini-Motif language model. Head layout and routing follow Motif f2cad411."""
import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.vision import PolyNormFFN, RMSNorm, StreamMapping, init_linear, seeded_generator


@dataclass(frozen=True)
class DecoderConfig:
    dim: int = 768
    ffn_hidden: int = 2048
    norm_eps: float = 1e-6
    vocab: int = 32768
    context: int = 512


def rotate(x: Tensor, positions: Tensor) -> Tensor:
    freq = 10000 ** (-torch.arange(0, 32, 2, device=x.device).float() / 32)
    angle = (positions[:, None] * freq)[None, :, None, :]
    a, b = x.float().unflatten(-1, (16, 2)).unbind(-1)
    return torch.stack((a * angle.cos() - b * angle.sin(),
                        b * angle.cos() + a * angle.sin()), dim=-1).flatten(-2).to(x.dtype)


class GDLA(nn.Module):
    def __init__(self, layer: int, seed: int):
        super().__init__()
        self.local = layer % 4 != 0
        self.q_down = nn.Linear(768, 128, bias=False)
        self.q_norm = RMSNorm(128, 1e-6)
        self.q_up = nn.Linear(128, 15 * 64, bias=False)
        self.kv_down = nn.Linear(768, 128 + 32, bias=False)
        self.kv_norm = RMSNorm(128, 1e-6)
        self.kv_up = nn.Linear(128, 3 * 96, bias=False)
        self.gate = nn.Linear(128, 768, bias=False)
        self.lam = nn.Linear(768, 12, bias=False)
        self.out = nn.Linear(768, 768, bias=False)
        for name in ("q_down", "q_up", "kv_down", "kv_up", "gate", "out"):
            std = 0.02 / math.sqrt(2 * (layer + 1)) if name == "out" else 0.02
            init_linear(getattr(self, name), std, seed, f"decoder.{layer}.{name}")
        nn.init.zeros_(self.lam.weight)

    def forward(self, x: Tensor) -> Tensor:
        positions = torch.arange(x.size(1), device=x.device)
        latent = self.q_norm(self.q_down(x))
        content, rotary = self.q_up(latent).unflatten(-1, (15, 64)).chunk(2, dim=-1)
        q = torch.cat((content, rotate(rotary, positions)), dim=-1)
        compressed, rotary = self.kv_down(x).split((128, 32), dim=-1)
        key, value = self.kv_up(self.kv_norm(compressed)).unflatten(-1, (3, 96)).split((32, 64), dim=-1)
        key = torch.cat((key, rotate(rotary.unsqueeze(2), positions).expand(-1, -1, 3, -1)), dim=-1)
        mask = None
        if self.local and x.size(1) > 128:
            distance = positions[:, None] - positions
            mask = (distance >= 0) & (distance < 128)
        heads = F.scaled_dot_product_attention(
            q.transpose(1, 2), key.transpose(1, 2).repeat_interleave(5, dim=1),
            value.transpose(1, 2).repeat_interleave(5, dim=1),
            attn_mask=mask, is_causal=mask is None,
        ).transpose(1, 2).unflatten(2, (3, 5))
        with torch.autocast(device_type=x.device.type, enabled=False):
            lam = self.lam(x.float()).sigmoid().unflatten(-1, (3, 4)).unsqueeze(-1)
            diff = heads[:, :, :, :4].float() - lam * heads[:, :, :, 4:].float()
        return self.out(diff.flatten(2).to(heads.dtype) * self.gate(latent).sigmoid())


def sequence_auxiliary(scores, indices):
    assignments = F.one_hot(indices, scores.size(-1)).sum((1, 2))
    fractions = assignments.float() / (indices.size(1) * indices.size(2))
    normalized = scores / (scores.sum(-1, keepdim=True) + 1e-20)
    loss = scores.size(-1) * (fractions * normalized.mean(1)).sum(-1).mean()
    return loss, normalized, assignments.sum(0)


class Experts(nn.Module):
    def __init__(self, config: DecoderConfig, layer: int, seed: int):
        super().__init__()
        role = f"decoder.{layer}"
        expert = replace(config, ffn_hidden=512)
        self.shared = PolyNormFFN(expert, layer, seed, f"{role}.shared")
        self.experts = nn.ModuleList(PolyNormFFN(expert, layer, seed, f"{role}.expert.{i}") for i in range(8))
        self.router = nn.Linear(config.dim, 8, bias=False)
        # torchtitan 0.2.0 TokenChoiceTopKRouter.init_weights uses the default truncation bounds.
        nn.init.trunc_normal_(self.router.weight, std=0.02 / math.sqrt(2 * (layer + 1)),
                              generator=seeded_generator(seed, f"{role}.router"))
        self.register_buffer("expert_bias", torch.zeros(8))

    def forward(self, x: Tensor, routing_stats=False):
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = self.router(x.float()).sigmoid()
            indices = (scores + self.expert_bias).topk(2, dim=-1).indices
            selected = scores.gather(-1, indices)
            weights = 2 * selected / selected.sum(-1, keepdim=True)
            aux, normalized, counts = sequence_auxiliary(scores, indices)
        flat = x.flatten(0, 1)
        routed = torch.zeros_like(flat, dtype=torch.float32)
        for i, expert in enumerate(self.experts):
            token, slot = (indices.reshape(-1, 2) == i).nonzero(as_tuple=True)
            if token.numel():
                contribution = expert(flat[token]).float() * weights.reshape(-1, 2)[token, slot, None]
                routed = routed.index_add(0, token, contribution)
        out = self.shared(x) + routed.view_as(x).to(x.dtype)
        if routing_stats:
            p = normalized.detach()
            return out, aux, counts, -torch.special.xlogy(p, p).sum()
        return out, aux, counts


class DecoderBlock(nn.Module):
    def __init__(self, config: DecoderConfig, layer: int, seed: int):
        super().__init__()
        self.attn = GDLA(layer, seed)
        self.attn_norm = RMSNorm(config.dim, config.norm_eps)
        self.ffn_norm = RMSNorm(config.dim, config.norm_eps)
        self.attn_map = StreamMapping(config, seed, f"decoder.{layer}.attn_map")
        self.ffn_map = StreamMapping(config, seed, f"decoder.{layer}.ffn_map")
        self.moe = layer != 0
        self.ffn = Experts(config, layer, seed) if self.moe else PolyNormFFN(config, layer, seed, "decoder.0.ffn")

    def forward(self, x, routing_stats=False):
        reduced, post, mixed = self.attn_map(x, 1.0)
        x = (mixed + post * self.attn(self.attn_norm(reduced)).unsqueeze(-2)).to(x.dtype)
        reduced, post, mixed = self.ffn_map(x, 1.0)
        if self.moe:
            value, aux, counts, *entropy = self.ffn(self.ffn_norm(reduced), routing_stats)
        else:
            value = self.ffn(self.ffn_norm(reduced))
            aux, counts = x.new_zeros(()), torch.zeros(8, device=x.device, dtype=torch.long)
            entropy = []
        return ((mixed + post * value.unsqueeze(-2)).to(x.dtype), aux, counts, *entropy)


class Decoder(nn.Module):
    def __init__(self, seed: int = 42):
        super().__init__()
        config = self.config = DecoderConfig()
        self.embedding = nn.Embedding(config.vocab, config.dim)
        nn.init.trunc_normal_(self.embedding.weight, std=0.02, a=-0.06, b=0.06,
                              generator=seeded_generator(seed, "decoder.embedding"))
        self.blocks = nn.ModuleList(DecoderBlock(config, layer, seed) for layer in range(12))
        self.norm = RMSNorm(config.dim, config.norm_eps)

    def forward(self, embeddings, routing_stats=False):
        if embeddings.ndim != 3 or not 1 <= embeddings.size(1) <= self.config.context:
            raise ValueError("expected a sequence of 1 to 512 embeddings")
        x = embeddings.unsqueeze(2).expand(-1, -1, 4, -1)
        auxiliary, routing, entropies = [], [], []
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                x, aux, counts, *entropy = checkpoint(block, x, routing_stats, use_reentrant=False)
            else:
                x, aux, counts, *entropy = block(x, routing_stats)
            if block.moe:
                auxiliary.append(aux)
                routing.append(counts)
                entropies.extend(entropy)
        hidden = self.norm(x.mean(2))
        result = F.linear(hidden, self.embedding.weight), torch.stack(auxiliary), torch.stack(routing)
        return (*result, torch.stack(entropies)) if routing_stats else result
