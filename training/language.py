"""Train the shared CP-1 from scratch for exactly 100M effective next-token targets."""
import argparse
import json
import math
import random
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from data.language import BUDGETS, LANGUAGES, blocks, file_hash, training_blocks
from models.decoder import Decoder
from training.config import TrainingConfig
from training.targets import target_loss
from training.vision import checkpoint, code_provenance, learning_rate, optimizer_for, record, write_json


class RoutingPolicy:
    def __init__(self, path, device):
        values = json.loads(path.read_text())
        weights = values["sequence_aux_weights"]
        bias = values["bias_update"]
        if len(weights) != 11 or any(not math.isfinite(w) or w < 0 for w in [bias, *weights]):
            raise ValueError("supply the approved 11 per-layer aux weights and nonnegative bias update")
        self.weights = torch.tensor(weights, device=device, dtype=torch.float32)
        self.bias_rate = bias

    @torch.no_grad()
    def update(self, decoder, counts):
        for block, count in zip(decoder.blocks[1:], counts.float()):
            delta = self.bias_rate * (count.mean() - count).sign()
            block.ffn.expert_bias.add_(delta - delta.mean())


def runtime():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("training requires native CUDA BF16")
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "vram": torch.cuda.get_device_properties(0).total_memory}


class Packed:
    def __init__(self, root, split, meta):
        self.arrays = {}
        for lang, n in zip(LANGUAGES, BUDGETS[split]):
            path = root / f"{split}-{lang}.bin"
            if file_hash(path) != meta["files"][path.name] or path.stat().st_size != (n + 1) * 2:
                raise ValueError(f"packed dataset mismatch: {path}")
            self.arrays[lang] = np.memmap(path, mode="r", dtype="<u2")

    def sample(self, row, device):
        lang, start, end = row
        ids = torch.from_numpy(self.arrays[lang][start:end+1].astype(np.int64))
        return ids.unsqueeze(0).to(device)


@torch.inference_mode()
def evaluate(model, source, split, device):
    totals = {lang: [0.0, 0] for lang in LANGUAGES}
    model.eval()
    for row in blocks(BUDGETS[split], 42):
        ids = source.sample(row, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(model.embedding(ids))
            ce, n = target_loss(logits, ids)
        totals[row[0]][0] += ce.item()
        totals[row[0]][1] += n.item()
    model.train()
    return {"ce": sum(v[0] for v in totals.values()) / sum(v[1] for v in totals.values()),
            "by_language": {k: {"ce": s/n, "targets": n} for k, (s,n) in totals.items()}}


def train(args):
    device = torch.device("cuda")
    env = runtime()
    meta = json.loads((args.data / "dataset.json").read_text())
    train_data = Packed(args.data, "train", meta)
    val_data = Packed(args.data, "val", meta)
    plan = training_blocks()
    steps = len(plan) // 16
    policy = RoutingPolicy(args.routing, device)
    config = TrainingConfig(microbatch=1, accumulation=16)
    provenance = {"environment": env, "code": code_provenance(), "data": meta, "seed": 42,
                  "routing": json.loads(args.routing.read_text()), "steps": steps}
    run = args.runs / f"cp1-language-{uuid4().hex[:12]}"
    run.mkdir(parents=True)
    write_json(run / "run.json", provenance)
    print(run, flush=True)
    torch.manual_seed(42)
    random.seed(42)
    model = Decoder().to(device)
    optimizer = optimizer_for(model, config)
    start_step = targets = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved["provenance"] != provenance:
            raise ValueError("resume source, runtime, dataset or settings differ")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step, targets = saved["step"], saved["targets"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved

    def save(name, step):
        checkpoint(run / name, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                   targets=targets, provenance=provenance, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))

    if not start_step:
        save("cp-0-language.pt", 0)
    for step in range(start_step+1, steps+1):
        tick = time.perf_counter()
        batch = plan[16*(step-1):16*step]
        denominator = sum(end-start for _, start, end in batch)
        optimizer.zero_grad(set_to_none=True)
        lr = learning_rate(step, steps, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        counts = torch.zeros(11, 8, device=device, dtype=torch.long)
        ce_sum = aux_sum = 0.0
        for row in batch:
            ids = train_data.sample(row, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux, routed = model(model.embedding(ids))
                ce, n = target_loss(logits, ids)
                auxiliary = (aux * policy.weights).sum()
                loss = (ce + n * auxiliary) / denominator
            loss.backward()
            counts += routed
            ce_sum += ce.detach().item()
            aux_sum += auxiliary.detach().item() * n.item()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        policy.update(model, counts)
        targets += denominator
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-tick
        record(run, "train", step=step, target_tokens=targets, ce=ce_sum/denominator, auxiliary_loss=aux_sum/denominator,
               lr=lr, grad_norm=norm.item(), seconds=elapsed, targets_per_second=denominator/elapsed,
               peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if targets % 5_000_000 == 0:
            record(run, "validation", step=step, target_tokens=targets, **evaluate(model, val_data, "val", device))
            if targets in (10_000_000, 20_000_000, 50_000_000, 75_000_000, 100_000_000):
                save(f"cp-1-language-{targets//1_000_000}m.pt", step)
    if targets != 100_000_000:
        raise RuntimeError("target budget mismatch")
    write_json(run / "summary.json", {"target_tokens": targets, "steps": steps, "checkpoint": "cp-1-language-100m.pt"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--routing", type=Path, required=True)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    train(cli.parse_args())
