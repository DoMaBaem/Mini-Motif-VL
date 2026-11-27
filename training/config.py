"""Typed configuration for the approved Vision B0 run."""
from dataclasses import dataclass, replace
from pathlib import Path

import yaml


@dataclass(frozen=True)
class VisionConfig:
    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    dim: int = 384
    heads: int = 6
    head_dim: int = 64
    ffn_hidden: int = 1024
    num_classes: int = 100
    window_size: int = 7
    attention: str = "mha"
    ffn: str = "swiglu"
    residual: str = "addition"
    attention_pattern: tuple[str, ...] = ("window", "window", "window", "global") * 2
    norm_eps: float = 1e-6
    rope_theta: float = 10_000.0

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def patch_tokens(self) -> int:
        return self.grid ** 2


VISION_VARIANTS = {
    "b0": VisionConfig(),
    "a1": replace(VisionConfig(), attention="differential_v2"),
    "f1": replace(VisionConfig(), ffn="gelu", ffn_hidden=1536),
    "f2": replace(VisionConfig(), ffn="gated_polynorm"),
    "r1": replace(VisionConfig(), residual="mhc"),
    "r2": replace(VisionConfig(), residual="modified_mhc"),
    "g0": replace(VisionConfig(), attention_pattern=("global",) * 8),
}


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 10
    microbatch: int = 16
    accumulation: int = 1
    peak_lr: float = 1e-4
    min_lr: float = 1e-6
    betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-8
    weight_decay: float = 0.05
    warmup_fraction: float = 0.05
    val_fraction: float = 0.05
    clip_norm: float = 1.0
    precision: str = "bf16"
    gradient_checkpointing: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    model: VisionConfig
    training: TrainingConfig
    seed: int


def load_config(path: Path, variant: str = "b0") -> ExperimentConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"seed", "model", "training"}:
        raise ValueError("expected seed, model and training sections")
    if not isinstance(raw["model"], dict) or not isinstance(raw["training"], dict):
        raise ValueError("model and training must be mappings")
    model = VisionConfig(**{**raw["model"], "attention_pattern": tuple(raw["model"]["attention_pattern"])})
    training = TrainingConfig(**{**raw["training"], "betas": tuple(raw["training"]["betas"])})
    if type(raw["seed"]) is not int or raw["seed"] != 42:
        raise ValueError("the approved B0 seed is 42")
    if (
        model != VisionConfig() or training != TrainingConfig()
        or type(training.gradient_checkpointing) is not bool
    ):
        raise ValueError("this entry point is for the fixed B0 architecture and training settings")
    return ExperimentConfig(VISION_VARIANTS[variant], training, raw["seed"])
