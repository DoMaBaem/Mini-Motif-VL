"""Count forward convolution and matrix products per classified 224x224 image."""
import argparse
import json
from pathlib import Path

from training.candidates import from_checkpoint
from training.config import VISION_VARIANTS


def product(m, n, k):
    return 2 * m * n * k


def count(spec):
    if isinstance(spec, dict) and spec.get("name") == "deit_small_patch16_224":
        if spec["num_classes"] != 100 or spec["pretrained"]:
            raise ValueError("unsupported DeiT control")
        # 196 patches are projected; the class token also enters each transformer block.
        dim, hidden, patches, tokens = 384, 1536, 196, 197
        classes = 100
        key_lengths = [tokens] * 12
        patch_width = 16 * 16 * 3
        gated, differential, streams = False, False, False
        heads = 6
    else:
        config = from_checkpoint(spec) if isinstance(spec, dict) else spec
        dim, hidden = config.dim, config.ffn_hidden
        heads, classes = config.heads, config.num_classes
        tokens = patches = config.patch_tokens
        patch_width = config.in_channels * config.patch_size**2
        key_lengths = [config.window_size**2 if scope == "window" else tokens
                       for scope in config.attention_pattern]
        gated = config.ffn != "gelu"
        differential = config.attention == "differential_v2"
        streams = config.residual != "addition"
    layers = len(key_lengths)
    costs = {
        "patch_projection": product(patches, dim, patch_width),
        "qkv_and_output": layers * (4 + int(differential)) * product(tokens, dim, dim),
        "lambda_projection": layers * product(tokens, heads, dim) if differential else 0,
        "qk_and_av": (1 + int(differential)) * sum(2 * product(tokens, n, dim) for n in key_lengths),
        "ffn_projections": layers * (2 + int(gated)) * product(tokens, hidden, dim),
        "stream_mapping_projection": layers * 2 * product(tokens, 24, 4 * dim) if streams else 0,
        "stream_residual_matmul": layers * 2 * tokens * product(4, dim, 4) if streams else 0,
        "classification": product(1, classes, dim),
    }
    return {
        "flops_per_image": sum(costs.values()), "gflops_per_image": sum(costs.values()) / 1e9,
        "parts": costs, "input_shape": [1, 3, 224, 224],
        "convention": "Forward GEMM, convolution and QK/AV; multiply and add each count as one. "
                      "Excludes elementwise, normalization, nonlinearities, pooling, bias and data movement.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="Run directory containing the actual model configuration")
    source.add_argument("--variant", choices=(*VISION_VARIANTS, "deit-s16"))
    args = cli.parse_args()
    if args.run:
        model = json.loads((args.run / "run.json").read_text())["config"]["model"]
    elif args.variant == "deit-s16":
        model = {"name": "deit_small_patch16_224", "num_classes": 100, "pretrained": False}
    else:
        model = VISION_VARIANTS[args.variant]
    print(json.dumps(count(model), indent=2))
