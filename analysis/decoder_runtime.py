"""Time a disposable CP-1 decoder on synthetic 512-token sequences for scheduling."""
import argparse
import json
import time
from pathlib import Path

import torch

from data.language import BUDGETS, TRAIN_TARGETS, VALIDATION_INTERVAL
from models.decoder import Decoder
from training.config import TrainingConfig
from training.language import runtime
from training.targets import target_loss
from training.vision import code_provenance, optimizer_for


def measure():
    environment = runtime()
    torch.manual_seed(42)
    model = Decoder().cuda().train()
    config = TrainingConfig(microbatch=1, accumulation=16)
    optimizer = optimizer_for(model, config)
    zero_weights = torch.zeros(11, device="cuda")
    generator = torch.Generator().manual_seed(42)
    examples = torch.randint(0, 32768, (5, 16, 1, 512), generator=generator)
    elapsed = []
    torch.cuda.reset_peak_memory_stats()
    for batch in examples:
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for sequence in batch:
            ids = sequence.to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, auxiliary, _ = model(model.embedding(ids))
                ce, count = target_loss(logits, ids)
                loss = (ce + count * (zero_weights * auxiliary).sum()) / (16 * 511)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)
        print(f"Disposable decoder timing update {len(elapsed)}/5, {elapsed[-1]:.3f} seconds", flush=True)
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        timings = []
        for batch in examples[:2]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            for sequence in batch:
                ids = sequence.to("cuda")
                logits, _, _ = model(model.embedding(ids))
                target_loss(logits, ids)
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - start)
    train_rate = 3 * 16 * 511 / sum(elapsed[2:])
    val_rate = 16 * 511 / timings[1]
    return {
        "scope": "Synthetic timing only. Discarded weights, graph includes zero-weight sequence auxiliary "
                 "loss; no routing bias updates, dataset read, model selection, checkpoint writes or transfers to storage.",
        "code": code_provenance(), "environment": environment, "seed": 42, "microbatch": 1,
        "accumulation": 16, "sequence_length": 512, "targets_per_update": 16 * 511,
        "train_warmup_updates": 2, "train_timed_updates": 3, "update_seconds": elapsed,
        "validation_batch_seconds": timings, "validation_warmup_batches": 1,
        "train_target_tokens_per_second": train_rate, "validation_target_tokens_per_second": val_rate,
        "training_budget_targets": TRAIN_TARGETS,
        "estimated_train_hours": TRAIN_TARGETS / train_rate / 3600,
        "estimated_20_validations_hours": (TRAIN_TARGETS // VALIDATION_INTERVAL) * sum(BUDGETS["val"]) / val_rate / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    path = cli.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as out:
        json.dump(measure(), out, indent=2)
        out.write("\n")
