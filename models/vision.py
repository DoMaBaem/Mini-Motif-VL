"""From-scratch Vision B0 with tiled, bidirectional SDPA."""
import math
from hashlib import sha256

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from training.config import VisionConfig


def seeded_generator(seed: int, role: str) -> torch.Generator:
    digest = sha256(f"{seed}:{role}".encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "big"))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        values = x.float()
        inverse_rms = (values.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return (values * inverse_rms * self.weight.float()).to(x.dtype)


class Rotary2D(nn.Module):
    def __init__(self, grid: int, head_dim: int, theta: float):
        super().__init__()
        if head_dim % 4:
            raise ValueError("2D RoPE requires head_dim divisible by four")
        self.grid = grid
        self.head_dim = head_dim
        self.theta = theta

    def forward(self, device: torch.device) -> tuple[Tensor, Tensor]:
        axis_dim = self.head_dim // 2
        freqs = self.theta ** (-torch.arange(0, axis_dim, 2, device=device, dtype=torch.float32) / axis_dim)
        rows = torch.arange(self.grid, device=device).repeat_interleave(self.grid)
        cols = torch.arange(self.grid, device=device).repeat(self.grid)
        angles = torch.cat((rows[:, None] * freqs, cols[:, None] * freqs), dim=-1)
        return angles.cos(), angles.sin()

    @staticmethod
    def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
        return rotated.flatten(-2).to(x.dtype)


def tile_windows(x: Tensor, grid: int, window: int) -> Tensor:
    """[B,H,G²,D] -> [B*(G/W)²,H,W²,D], row major within each tile."""
    batch, heads, _, dim = x.shape
    side = grid // window
    return (
        x.reshape(batch, heads, side, window, side, window, dim)
        .permute(0, 2, 4, 1, 3, 5, 6)
        .reshape(batch * side**2, heads, window**2, dim)
    )


def untile_windows(x: Tensor, grid: int, window: int) -> Tensor:
    tiles, heads, _, dim = x.shape
    side = grid // window
    batch = tiles // side**2
    return (
        x.reshape(batch, side, side, heads, window, window, dim)
        .permute(0, 3, 1, 4, 2, 5, 6)
        .reshape(batch, heads, grid**2, dim)
    )


def init_linear(layer: nn.Linear, std: float, seed: int, role: str) -> None:
    nn.init.trunc_normal_(
        layer.weight, std=std, a=-3 * std, b=3 * std, generator=seeded_generator(seed, role)
    )
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class VisionAttention(nn.Module):
    def __init__(self, config: VisionConfig, layer: int, seed: int):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.head_dim
        self.grid = config.grid
        self.window = config.window_size if config.attention_pattern[layer] == "window" else None
        self.q = nn.Linear(config.dim, config.dim, bias=False)
        self.k = nn.Linear(config.dim, config.dim, bias=False)
        self.v = nn.Linear(config.dim, config.dim, bias=False)
        self.out = nn.Linear(config.dim, config.dim, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps)
        init_linear(self.q, 0.02, seed, f"vision.{layer}.q")
        init_linear(self.k, 0.02, seed, f"vision.{layer}.k")
        init_linear(self.v, 0.02, seed, f"vision.{layer}.v")
        depth_std = 0.02 / math.sqrt(2 * (layer + 1))
        init_linear(self.out, depth_std, seed, f"vision.{layer}.out")

    def to_heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        q = Rotary2D.rotate(self.q_norm(self.to_heads(self.q(x))), cos, sin)
        k = Rotary2D.rotate(self.k_norm(self.to_heads(self.k(x))), cos, sin)
        v = self.to_heads(self.v(x))
        if self.window is not None:
            q, k, v = (tile_windows(t, self.grid, self.window) for t in (q, k, v))
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        if self.window is not None:
            attended = untile_windows(attended, self.grid, self.window)
        return self.out(attended.transpose(1, 2).flatten(-2))


class SwiGLU(nn.Module):
    def __init__(self, config: VisionConfig, layer: int, seed: int):
        super().__init__()
        self.gate = nn.Linear(config.dim, config.ffn_hidden, bias=False)
        self.up = nn.Linear(config.dim, config.ffn_hidden, bias=False)
        self.down = nn.Linear(config.ffn_hidden, config.dim, bias=False)
        depth_std = 0.02 / math.sqrt(2 * (layer + 1))
        init_linear(self.gate, 0.02, seed, f"vision.{layer}.gate")
        init_linear(self.up, depth_std, seed, f"vision.{layer}.up")
        init_linear(self.down, depth_std, seed, f"vision.{layer}.down")

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class VisionBlock(nn.Module):
    def __init__(self, config: VisionConfig, layer: int, seed: int):
        super().__init__()
        self.attn_norm = RMSNorm(config.dim, config.norm_eps)
        self.ffn_norm = RMSNorm(config.dim, config.norm_eps)
        self.attention = VisionAttention(config, layer, seed)
        self.ffn = SwiGLU(config, layer, seed)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attention(self.attn_norm(x), cos, sin)
        return x + self.ffn(self.ffn_norm(x))


class VisionEncoder(nn.Module):
    """Return the row-major patch sequence used by classification and alignment."""

    def __init__(self, config: VisionConfig, seed: int, gradient_checkpointing: bool):
        super().__init__()
        if config != VisionConfig():
            raise ValueError("only Vision B0 is implemented")
        self.config = config
        self.gradient_checkpointing = gradient_checkpointing
        self.patch = nn.Conv2d(
            config.in_channels, config.dim, kernel_size=config.patch_size, stride=config.patch_size
        )
        nn.init.xavier_uniform_(self.patch.weight, generator=seeded_generator(seed, "vision.patch"))
        nn.init.zeros_(self.patch.bias)
        self.rope = Rotary2D(config.grid, config.head_dim, config.rope_theta)
        self.blocks = nn.ModuleList(
            VisionBlock(config, layer, seed) for layer in range(len(config.attention_pattern))
        )

    def forward(self, images: Tensor) -> Tensor:
        config = self.config
        if images.ndim != 4 or images.shape[1:] != (config.in_channels, config.image_size, config.image_size):
            raise ValueError("expected RGB input [batch, 3, 224, 224]")
        tokens = self.patch(images).flatten(2).transpose(1, 2)
        cos, sin = self.rope(tokens.device)
        for block in self.blocks:
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, cos, sin, use_reentrant=False)
            else:
                tokens = block(tokens, cos, sin)
        return tokens


class VisionClassifier(nn.Module):
    def __init__(self, config: VisionConfig, seed: int, gradient_checkpointing: bool):
        super().__init__()
        self.encoder = VisionEncoder(config, seed, gradient_checkpointing)
        self.head = nn.Linear(config.dim, config.num_classes)
        init_linear(self.head, 0.02, seed, "vision.classifier")

    def forward(self, images: Tensor) -> Tensor:
        return self.head(self.encoder(images).mean(dim=1))
