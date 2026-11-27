"""Evaluate a filter-normalized 21 by 21 loss section on one fixed ImageNet100 VAL batch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from data.imagenet100 import VisionSplit
from data.language import file_hash
from models.vision import VisionClassifier
from training.candidates import from_checkpoint


def direction(weight, name, axis):
    seed_bytes = hashlib.sha256(f"42/{axis}/{name}".encode()).digest()[:8]
    rng = torch.Generator(device="cpu").manual_seed(int.from_bytes(seed_bytes, "big"))
    noise = torch.randn(weight.shape, generator=rng).to(weight.device)
    flattened = noise.flatten(1)
    scale = weight.flatten(1).norm(dim=1) / flattened.norm(dim=1).clamp_min(1e-30)
    return (flattened * scale[:, None]).reshape_as(weight)


@torch.inference_mode()
def measure(path, data, sample_manifest, output):
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    provenance = saved["provenance"]
    model = VisionClassifier(from_checkpoint(provenance["config"]["model"]), 42, False)
    model.load_state_dict(saved["model"])
    model.encoder.post_multiplier = saved["post_multiplier"]
    model.cuda().eval()
    split = VisionSplit(data, "val", 224)
    if split.provenance != provenance["dataset"]:
        raise ValueError("checkpoint and validation data differ")
    ids = sample_manifest.read_text().splitlines()[:16]
    if len(set(ids)) != 16:
        raise ValueError("expected a fixed batch of 16 distinct VAL IDs")
    lookup = {row["source_id"]: i for i, row in enumerate(split.rows)}
    images, labels = zip(*(split[lookup[key]] for key in ids))
    images, labels = torch.stack(images).cuda(), torch.tensor(labels, device="cuda")
    weights = []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            w = module.weight
            weights.append((w, w.clone(), direction(w, name, "u"), direction(w, name, "v")))
    def loss():
        # Changing weights in place requires disabling autocast's weight cache.
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return F.cross_entropy(model(images).float(), labels).item()
    points = []
    backend = provenance["runtime"]["selected_backend"]
    with sdpa_kernel(getattr(SDPBackend, backend)):
        original = loss()
        for i in range(-10, 11):
            for j in range(-10, 11):
                for w, center, u, v in weights:
                    w.copy_(center).add_(u, alpha=i / 100).add_(v, alpha=j / 100)
                ce = loss()
                if i == 0 and j == 0 and ce != original:
                    raise ValueError("unperturbed center differs from checkpoint loss")
                points.append((i / 100, j / 100, ce))
            print(f"alpha {i/100:.2f} evaluated", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "surface.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["alpha", "beta", "validation_batch_ce"])
        writer.writerows(points)
    summary = dict(checkpoint=str(path), checkpoint_sha256=file_hash(path), checkpoint_step=saved["step"],
                   config_sha256=provenance["config_sha256"], validation_ids=ids, data=split.provenance,
                   backend=backend, dtype="BF16 forward, FP32 cross-entropy", seed=42,
                   method="Conv2d and Linear weights scaled per output filter; other parameters fixed",
                   center_ce=original, points=len(points), surface_sha256=file_hash(output / "surface.csv"))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"center CE {original:.8f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "data", "sample-manifest", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    measure(args.checkpoint, args.data, args.sample_manifest, args.output)
