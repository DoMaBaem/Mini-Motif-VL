"""Run the measured B0 pilot or the fixed full Vision B0 experiment."""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import time
import traceback
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader

from data.imagenet100 import VisionSplit, verify_splits
from models.vision import VisionClassifier, seeded_generator
from training.candidates import COMBINATIONS, resolve
from training.config import VISION_VARIANTS, TrainingConfig, load_config
from training.environment import inspect_environment


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def code_provenance() -> dict:
    root = Path(__file__).resolve().parents[1]
    executable = shutil.which("git") or root / ".venv-tools/git-package/usr/bin/git"
    try:
        git = subprocess.run([executable, "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        commit = git.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    files = sorted(path for directory in ("training", "data", "models")
                   for path in (root / directory).glob("*.py"))
    return {"commit": commit,
            "source_sha256": {path.relative_to(root).as_posix(): sha256(path.read_bytes()) for path in files}}


def record(run: Path, event: str, **metrics) -> None:
    line = json.dumps({"event": event, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                       **metrics}, allow_nan=False)
    with (run / "metrics.jsonl").open("a", encoding="utf-8") as out:
        out.write(line + "\n")
    if os.environ.get("MINI_MOTIF_LOG_DIR"):
        print(line, flush=True)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checkpoint(path: Path, data: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def optimizer_for(model: VisionClassifier, config: TrainingConfig, *, trainable_only=False) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if trainable_only and not parameter.requires_grad:
            continue
        use_decay = parameter.ndim >= 2 and not name.endswith("bias")
        (decay if use_decay else no_decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config.peak_lr, betas=config.betas, eps=config.adam_eps,
    )


def learning_rate(step: int, total: int, config: TrainingConfig) -> float:
    warmup = max(1, round(total * config.warmup_fraction))
    if step <= warmup:
        return config.peak_lr * step / warmup
    fraction = (step - warmup) / (total - warmup)
    return config.min_lr + (config.peak_lr - config.min_lr) * (1 + math.cos(math.pi * fraction)) / 2


def make_loader(dataset: VisionSplit, batch: int, workers: int, epoch: int,
                start_batch: int = 0) -> DataLoader:
    dataset.epoch = epoch
    if dataset.split == "train":
        indices = torch.randperm(len(dataset), generator=seeded_generator(dataset.seed, f"data.{epoch}"))
        sampler = indices[start_batch * batch:].tolist()
    else:
        sampler = None
    return DataLoader(dataset, batch_size=batch, sampler=sampler, num_workers=workers,
                      pin_memory=True, drop_last=False,
                      generator=seeded_generator(dataset.seed, f"workers.{dataset.split}.{epoch}"))


@torch.inference_mode()
def validate(model: VisionClassifier, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    totals = torch.zeros(2, device=device)
    count = 0
    try:
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images)
                totals[0] += F.cross_entropy(logits, labels, reduction="sum")
            totals[1] += (logits.argmax(dim=-1) == labels).sum()
            count += labels.numel()
        loss, correct = totals.tolist()
        return {"ce": loss / count, "top1": correct / count, "images": count}
    finally:
        model.train()


def train(args: argparse.Namespace, run: Path) -> None:
    config = load_config(args.config)
    selection = json.loads(args.selection.read_text()) if args.selection else {}
    if args.variant != "deit-s16":
        config = replace(config, model=resolve(args.variant, selection))
    hparams = config.training
    warmup_timing_steps = 10
    environment = inspect_environment(config, args.device)
    write_json(run / "environment.json", environment)
    if not environment["ready_for_b0"]:
        raise RuntimeError("native CUDA BF16/SDPA forward/backward failed; see environment.json")
    device = torch.device("cuda", args.device)
    backend = getattr(SDPBackend, environment["selected_backend"])
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    train_split = VisionSplit(args.data, "train", config.model.image_size)
    val_split = VisionSplit(args.data, "val", config.model.image_size)
    verify_splits({"train": train_split.rows, "val": val_split.rows})
    batch = hparams.microbatch
    epoch_steps = math.ceil(len(train_split) / batch)
    full_steps = hparams.epochs * epoch_steps
    limit = full_steps if args.pilot_steps is None else args.pilot_steps
    val_steps = {math.ceil(full_steps * hparams.val_fraction * n)
                 for n in range(1, round(1 / hparams.val_fraction) + 1)}
    saved_steps = {0, *(math.ceil(full_steps * n / 100) for n in (10, 25, 50, 75, 100))}
    if args.pilot_steps is not None:
        saved_steps.update(range(50, limit, 50))
    provenance = {
        "config": asdict(config), "config_sha256": sha256(args.config.read_bytes()),
        "dataset": train_split.provenance, "code": code_provenance(),
        "runtime": {key: environment[key] for key in (
            "pytorch", "torchvision", "cuda_runtime", "gpu", "compute_capability", "selected_backend")},
    }
    if args.variant == "deit-s16":
        import timm
        provenance["config"]["model"] = {"name": "deit_small_patch16_224", "num_classes": 100,
                                        "pretrained": False, "timm": timm.__version__}
    if selection:
        provenance["validation_selection"] = selection
        provenance["variant"] = args.variant
    write_json(run / "run.json", {**provenance, "full_steps": full_steps, "limit": limit,
                                 "pilot": args.pilot_steps is not None, "workers": args.workers,
                                 "resume_from": str(args.resume) if args.resume else None})

    if args.variant == "deit-s16":
        model = timm.create_model("deit_small_patch16_224", pretrained=False, num_classes=100)
        model.set_grad_checkpointing(enable=hparams.gradient_checkpointing)
    else:
        model = VisionClassifier(config.model, config.seed, hparams.gradient_checkpointing)
    model = model.to(device)
    optimizer = optimizer_for(model, hparams)
    step = images_seen = 0
    carried_seconds = 0.0
    if args.resume is not None:
        # Resume from one's own run only. These checkpoints include Python RNG state.
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved["provenance"] != provenance or saved["full_steps"] != full_steps:
            raise ValueError("resume requires identical code, data, config and runtime")
        step, images_seen = saved["step"], saved["images_seen"]
        carried_seconds = saved["training_wall_seconds"]
        if not 0 <= step < limit:
            raise ValueError("resume checkpoint already reached the requested limit")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_cpu_rng"])
        torch.cuda.set_rng_state(saved["torch_cuda_rng"], device=device)

    started = time.perf_counter()
    session_start_step = step

    def save(step: int) -> None:
        filename = "cp-0.pt" if step == 0 else f"step-{step:06d}.pt"
        if step == full_steps:
            filename = f"cp-1-vision-{args.variant}.pt"
        checkpoint(run / filename, {
            "provenance": provenance, "full_steps": full_steps, "step": step, "images_seen": images_seen,
            "training_wall_seconds": carried_seconds + time.perf_counter() - started,
            "post_multiplier": getattr(getattr(model, "encoder", None), "post_multiplier", None),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "python_rng": random.getstate(), "torch_cpu_rng": torch.get_rng_state(),
            "torch_cuda_rng": torch.cuda.get_rng_state(device),
        })

    if step == 0:
        save(0)
    totals = {"images": 0, "seconds": 0.0}
    validation_seconds = 0.0
    loader_val = make_loader(val_split, batch, args.workers, 0)
    model.train()
    with sdpa_kernel(backend):
        for epoch in range(step // epoch_steps, hparams.epochs):
            if step >= limit:
                break
            loader = make_loader(train_split, batch, args.workers, epoch, step % epoch_steps)
            iterator = iter(loader)
            for _ in range(len(loader)):
                if step >= limit:
                    break
                tick = time.perf_counter()
                images, labels = next(iterator)
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                step += 1
                if config.model.residual == "modified_mhc":
                    model.encoder.post_multiplier = 2.0 - (step - 1) / (full_steps - 1)
                lr = learning_rate(step, full_steps, hparams)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(images), labels)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), hparams.clip_norm, error_if_nonfinite=True)
                ce = loss.item()
                if not math.isfinite(ce):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                optimizer.step()
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - tick
                images_seen += images.size(0)
                if step - session_start_step > warmup_timing_steps:
                    totals["images"] += images.size(0)
                    totals["seconds"] += elapsed
                counters = {"step": step, "epoch": epoch + 1, "images_seen": images_seen,
                            "patch_tokens": images_seen * config.model.patch_tokens, "merged_tokens": 0,
                            "text_tokens": 0, "target_tokens": 0,
                            "allocated_peak_bytes": torch.cuda.max_memory_allocated(device),
                            "reserved_peak_bytes": torch.cuda.max_memory_reserved(device)}
                record(run, "train", split="train", ce=ce, auxiliary_loss=None, lr=lr,
                       grad_norm=norm.item(), step_seconds=elapsed, images_per_second=images.size(0) / elapsed,
                       **counters)
                if step in val_steps or step == limit:
                    tick = time.perf_counter()
                    metrics = validate(model, loader_val, device)
                    elapsed_validation = time.perf_counter() - tick
                    validation_seconds += elapsed_validation
                    record(run, "validation", split="val", validation_seconds=elapsed_validation,
                           scheduled=step in val_steps, **metrics, **counters)
                    print(f"step {step}/{limit} | VAL CE {metrics['ce']:.5f} | top-1 {metrics['top1']:.2%}", flush=True)
                elif step % 25 == 0:
                    print(f"step {step}/{limit} | train CE {ce:.5f} | {images.size(0) / elapsed:.1f} img/s", flush=True)
                if step in saved_steps or step in val_steps or step == limit:
                    save(step)

    wall = time.perf_counter() - started
    throughput = totals["images"] / totals["seconds"] if totals["seconds"] else None
    estimated_hours = None
    if args.pilot_steps is not None and throughput is not None:
        estimated_hours = (len(train_split) * hparams.epochs / throughput
                           + len(val_steps) * validation_seconds) / 3600
    write_json(run / "summary.json", {
        "step": step, "images_seen": images_seen, "patch_tokens": images_seen * config.model.patch_tokens,
        "session_wall_seconds": wall, "total_training_wall_seconds": wall + carried_seconds,
        "total_training_wall_hours": (wall + carried_seconds) / 3600,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_images_per_second_excluding_first_10_steps_of_session": throughput,
        "measured_training_images": totals["images"], "measured_training_step_seconds": totals["seconds"],
        "session_validation_seconds": validation_seconds,
        f"estimated_full_{args.variant}_wall_hours_excluding_checkpoints_and_startup": estimated_hours,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), "backend": backend.name,
    })
    print(f"Summary: {run / 'summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=(*VISION_VARIANTS, *COMBINATIONS, "deit-s16"), default="b0")
    parser.add_argument("--selection", type=Path, help="JSON containing VAL-selected axes and optional global_source")
    parser.add_argument("--config", type=Path, default=Path("configs/vision/b0.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data-cache/imagenet100"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pilot-steps", type=int)
    modes.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if (args.variant in COMBINATIONS) != (args.selection is not None):
        parser.error("--selection is required for C1–C4 and G*, and only for those comparisons")
    if args.workers < 0 or args.device < 0:
        parser.error("workers and device must be nonnegative")
    if args.pilot_steps is not None and not 100 <= args.pilot_steps <= 200:
        parser.error("--pilot-steps must be in [100, 200]")
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    mode = "pilot" if args.pilot_steps is not None else "full"
    run = args.runs / f"{args.variant}-{mode}-{now}-{uuid4().hex[:8]}"
    run.mkdir(parents=True)
    print(f"Run directory: {run}", flush=True)
    try:
        train(args, run)
    except (Exception, KeyboardInterrupt):
        (run / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
