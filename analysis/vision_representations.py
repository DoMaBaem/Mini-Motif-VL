"""Measure uncentered spectra, attention entropy and RMS outliers on a fixed VAL sample."""
import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader, Subset

from data.imagenet100 import VisionSplit
from data.language import file_hash
from models.vision import Rotary2D, VisionClassifier, tile_windows
from training.candidates import from_checkpoint


def spectra(matrix):
    """Return descending singular values; double-precision Gram eigensolver on CPU."""
    x = matrix.detach().to(device="cpu", dtype=torch.float64)
    if x.size(-2) > x.size(-1):
        x = x.transpose(-1, -2)
    energy = torch.linalg.eigvalsh(x @ x.transpose(-1, -2)).flip(-1).clamp_min(0)
    return energy.sqrt()


def ranks(sigma):
    energy = sigma.square()
    total = energy.sum(-1, keepdim=True)
    p = energy / total.clamp_min(torch.finfo(energy.dtype).tiny)
    entropy = -torch.special.xlogy(p, p).sum(-1)
    stable = total.squeeze(-1) / energy[..., 0]
    normalized = entropy / math.log(sigma.size(-1)) if sigma.size(-1) > 1 else torch.zeros_like(entropy)
    metrics = torch.stack((stable, entropy, entropy.exp(), normalized), -1)
    return metrics.masked_fill(total == 0, float("nan"))


RANKS = ("stable_rank", "spectral_entropy_nats", "energy_effective_rank", "normalized_spectral_entropy")


def rank_report(sigmas):
    metrics = ranks(sigmas)
    valid = torch.isfinite(metrics).all(-1)
    report = {"valid_matrices": int(valid.sum()), "total_matrices": int(valid.numel())}
    for i, name in enumerate(RANKS):
        report[name] = float(metrics[valid, i].mean()) if valid.any() else None
    return report


def normalized_entropy(prob):
    if prob.size(-1) == 1:
        return torch.zeros_like(prob[..., 0])
    return -torch.special.xlogy(prob, prob).sum(-1) / math.log(prob.size(-1))


def attention_maps(attn, x, cos, sin):
    def tiled(tensor):
        return tile_windows(tensor, attn.grid, attn.window) if attn.window else tensor

    def rotary(proj, norm):
        return tiled(Rotary2D.rotate(norm(attn.to_heads(proj(x))), cos, sin))

    key = rotary(attn.k, attn.k_norm)
    def attention(proj):
        query = rotary(proj, attn.q_norm)
        with torch.autocast(x.device.type, enabled=False):
            return ((query.float() @ key.float().transpose(-1, -2)) / math.sqrt(attn.head_dim)).softmax(-1)

    signal = attention(attn.q)
    if attn.noise_q is None:
        return {"mha": signal}
    noise = attention(attn.noise_q)
    with torch.autocast(x.device.type, enabled=False):
        weight = tiled(attn.lambda_proj(x.float()).sigmoid().transpose(1, 2).unsqueeze(-1))
    absolute = (signal - weight * noise).abs()
    # Exact zero signed rows have no probability distribution and are excluded with a count.
    return {"signal": signal, "noise": noise, "abs_difference": absolute / absolute.sum(-1, keepdim=True)}


def outliers(x, eps):
    values = x.float()
    mean_square = values.square().mean(-1, keepdim=True)
    count = (values.abs() > 6 * (mean_square + eps).sqrt()).sum()
    return [values.numel(), float(values.square().sum(dtype=torch.float64)), int(count)]


@torch.inference_mode()
def measure(checkpoint, root, output):
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    provenance = saved["provenance"]
    cfg = from_checkpoint(provenance["config"]["model"])
    model = VisionClassifier(cfg, 42, False)
    model.encoder.post_multiplier = saved["post_multiplier"]
    model.load_state_dict(saved["model"])
    model.cuda().eval()
    split = VisionSplit(root, "val", 224)
    if provenance["dataset"] != split.provenance:
        raise ValueError("checkpoint dataset and VAL manifest differ")
    indices = random.Random(42).sample(range(len(split)), 256)
    ids = [split.rows[i]["source_id"] for i in indices]
    loader = DataLoader(Subset(split, indices), batch_size=8, num_workers=2, pin_memory=True)
    spectra_arrays = {}
    report = {}
    sigmas = defaultdict(list)
    outlier_counts = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    entropy_counts = defaultdict(list)
    hooks = []
    for i, block in enumerate(model.encoder.blocks, 1):
        layer = f"layer{i:02}"
        result = report[layer] = {"attention_scope": cfg.attention_pattern[i-1], "weights": {}}
        for name, module in block.named_modules():
            if isinstance(module, torch.nn.Linear):
                s = spectra(module.weight)
                result["weights"][name] = {"shape": list(module.weight.shape), **rank_report(s[None])}
                spectra_arrays[f"{layer}.{name}"] = s.numpy()

        def block_hook(_, args, hidden, layer=layer):
            with torch.autocast("cuda", enabled=False):
                if hidden.ndim == 4:
                    for j in range(hidden.size(2)):
                        outlier_counts[(layer, f"stream{j}")] += outliers(hidden[:, :, j], cfg.norm_eps)
                    hidden = hidden.float().mean(2)
                sigmas[layer].append(spectra(hidden))
                outlier_counts[(layer, "common")] += outliers(hidden, cfg.norm_eps)

        def attention_hook(attn, args, layer=layer):
            for name, probs in attention_maps(attn, *args).items():
                ent = normalized_entropy(probs)
                valid = torch.isfinite(ent)
                entropy_counts[(layer, name)].append(torch.stack((
                    torch.where(valid, ent, 0).sum((0, 2), dtype=torch.float64),
                    valid.sum((0, 2)), (~valid).sum((0, 2))
                )).cpu())
        hooks.append(block.register_forward_hook(block_hook))
        hooks.append(block.attention.register_forward_pre_hook(attention_hook))
    try:
        backend = getattr(SDPBackend, provenance["runtime"]["selected_backend"])
        with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(backend):
            for images, _ in loader:
                model(images.to("cuda", non_blocking=True))
    finally:
        for hook in hooks:
            hook.remove()
    for layer, batches in sigmas.items():
        s = torch.cat(batches)
        if s.shape != (256, 196):
            raise ValueError("incomplete fixed VAL activation set")
        report[layer]["hidden"] = rank_report(s)
        spectra_arrays[f"{layer}.hidden_mean_singular_values"] = s.mean(0).numpy()
    for (layer, role), (n, ss, count) in outlier_counts.items():
        report[layer].setdefault("outlier", {})[role] = dict(rms=math.sqrt(ss/n), elements=int(n),
                                                             above_6_rms=int(count), fraction=count/n)
    for (layer, role), batches in entropy_counts.items():
        sums, valid, invalid = torch.stack(batches).sum(0)
        report[layer].setdefault("attention_entropy", {})[role] = {
            "mean": float(sums.sum()/valid.sum()) if valid.sum() else None,
            "per_head": [float(s/n) if n else None for s,n in zip(sums,valid)],
            "valid_queries": valid.long().tolist(), "invalid_queries": invalid.long().tolist(),
        }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/"singular-values.npz", **spectra_arrays)
    manifest = "\n".join(ids) + "\n"
    (output/"val-ids.txt").write_text(manifest)
    summary = dict(checkpoint=str(checkpoint), checkpoint_sha256=file_hash(checkpoint), step=saved["step"],
                   full_steps=saved["full_steps"], post_multiplier=saved["post_multiplier"],
                   checkpoint_code=provenance["code"]["commit"], analysis_sha256=file_hash(Path(__file__)),
                   dataset_revision=split.provenance["revision"], val_sha256=split.provenance["sha256"]["val"],
                   val_ids_sha256=hashlib.sha256(manifest.encode()).hexdigest(), image_count=len(ids),
                   numerics="BF16 model, FP32 extracted attention, FP64 spectra, uncentered 196x384 per image.",
                   site="Block output after the FFN residual; common site averages four streams for mHC.",
                   layers=report)
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(output, "step", saved["step"], "images", len(ids), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--data", type=Path, default=Path("data-cache/imagenet100"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    measure(args.checkpoint, args.data, args.output)
