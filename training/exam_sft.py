"""Train and select a CSAT exam adapter on a completed C4 full-SFT checkpoint."""
import argparse
import json
import math
import os
import random
import sqlite3
import time
import traceback
from contextlib import closing, contextmanager
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import yaml

from data.csat import ExamDataset
from data.language import file_hash
from evaluation.artifacts import atomic_json
from evaluation.csat import evaluate_model
from models.decoder import Decoder
from models.lora import LoRAConfig, attach_lora
from models.vision import VisionClassifier
from models.vlm import Student
from tokenizers import Tokenizer
from training.candidates import from_checkpoint
from training.config import TrainingConfig
from training.routing import ROUTING_CONFIG, RoutingMetrics, RoutingPolicy, backward_loss
from training.targets import target_loss
from training.vision import code_provenance, optimizer_for, record

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/csat_lora.yaml"


def milestone_steps(total, fractions):
    if total < 1 or not fractions or fractions[0] != 0 or fractions[-1] != 1:
        raise ValueError("validation must include the original model and the last update")
    if any(not 0 <= f <= 1 for f in fractions) or list(fractions) != sorted(fractions):
        raise ValueError("invalid validation fractions")
    return sorted({math.ceil(total * f) for f in fractions})


def lr_for_update(step, total, settings):
    if not 1 <= step <= total or not 0 < settings["warmup_fraction"] <= 1:
        raise ValueError("invalid learning-rate schedule")
    warmup = math.ceil(settings["warmup_fraction"] * total)
    peak, floor = settings["peak_lr"], settings["min_lr"]
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return floor + .5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def selection_key(step, summary):
    score, ce = summary["subject_macro_accuracy_pct"], summary["target_ce"]
    if score is None or not math.isfinite(score) or ce is not None and not math.isfinite(ce):
        raise ValueError("invalid validation score")
    return -score, math.inf if ce is None else ce, step


def load_model(checkpoint, tokenizer_path, config, device):
    settings = config["model"]
    if file_hash(checkpoint) != settings["checkpoint_sha256"] or file_hash(tokenizer_path) != settings["tokenizer_sha256"]:
        raise ValueError("CP-5 checkpoint or tokenizer checksum differs from the experiment configuration")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if not (saved["complete"] and saved["stage"] == "extra_sft" and saved["variant"] == "c4"
            and saved["tokenizer"] == settings["tokenizer_sha256"]):
        raise ValueError("expected completed C4 CP-5 Full SFT checkpoint")
    spec = from_checkpoint(saved["vision_config"])
    model = Student(VisionClassifier(spec, 42, True).encoder, Decoder())
    model.vision.post_multiplier = saved["post_multiplier"]
    model.load_state_dict(saved["model"], strict=True)
    del saved
    params = settings["adapter"]
    adapter = LoRAConfig(rank=params["rank"], alpha=params["alpha"], dropout=params["dropout"],
                         targets=tuple(params["targets"]))
    attach_lora(model.language, adapter, config["train"]["seed"])
    model.to(device)
    model.set_stage("lora")
    learned = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if (sum(p.numel() for p in learned.values()) != params["expected_trainable_parameters"]
            or any(not k.endswith((".lora_a", ".lora_b")) or p.dtype != torch.float32 for k, p in learned.items())):
        raise ValueError("unexpected trainable parameters or adapter precision")
    return model, Tokenizer.from_file(str(tokenizer_path))


def adapter_state(model):
    return {k: p.detach().to("cpu", copy=True) for k, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def restore_adapter(model, state):
    model.set_stage("lora")  # Clears the merged inference weights of every LoRALinear.
    learned = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if state.keys() != learned.keys():
        raise ValueError("incompatible adapter keys")
    for key, p in learned.items():
        if state[key].shape != p.shape or state[key].dtype != p.dtype:
            raise ValueError(f"incompatible adapter tensor {key}")
        p.copy_(state[key])


def open_split(root, split, tokenizer, settings):
    dataset = ExamDataset(root, split, tokenizer)
    if dataset.digest != settings["split_sha256"][split] or len(dataset) != settings["split_sizes"][split]:
        raise ValueError(f"incompatible {split} manifest")
    dataset.verify_assets()
    return dataset


def _step_loss(model, dataset, i, device, policy, targets, microbatches, diagnostics):
    image, before, after, labels = dataset.batch(i, device, include_gold=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, aux, counts, entropies = model(image, before, after, routing_stats=True)
        if logits.shape[:2] != labels.shape:
            raise ValueError("image/prompt expansion differs from label sequence")
        ce, n = target_loss(logits, labels)
        weighted = aux * policy.weights
        loss = backward_loss(ce, targets, weighted.sum(), microbatches)
    if not torch.isfinite(loss).item() or n.item() != dataset.valid_target_count(i):
        raise ValueError(f"nonfinite loss or invalid target mask for {dataset.rows[i]['id']}")
    loss.backward()
    diagnostics.add(counts, entropies, weighted)
    return ce.item()


def train_update(model, dataset, indices, device, optimizer, config, policy):
    settings = config["train"]
    targets = sum(dataset.valid_target_count(i) for i in indices)
    if not indices or targets < 1:
        raise ValueError("empty optimizer update")
    model.set_stage("lora")
    optimizer.zero_grad(set_to_none=True)
    diagnostics = RoutingMetrics(device)
    ce_sum = sum(_step_loss(model, dataset, i, device, policy, targets, len(indices), diagnostics) for i in indices)
    learned = [p for p in model.parameters() if p.requires_grad]
    if any(p.grad is None for p in learned):
        raise ValueError("missing adapter gradient")
    norm = torch.nn.utils.clip_grad_norm_(learned, settings["global_grad_clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    return dict(examples=len(indices), target_tokens=targets, target_ce=ce_sum / targets,
                grad_norm=norm.item(), **diagnostics.report())


def _optimizer(model, settings):
    cfg = replace(TrainingConfig(), peak_lr=settings["peak_lr"], weight_decay=settings["weight_decay"],
                  betas=(settings["beta1"], settings["beta2"]), adam_eps=settings["epsilon"])
    return optimizer_for(model, cfg, trainable_only=True)


def _rng(device):
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _restore_rng(rng, device):
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)


def _save_state(path, state):
    # latest.pt is the commit point for one completed optimizer update and its validation.
    with NamedTemporaryFile(dir=path.parent, prefix=".exam-", suffix=".pt", delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(state, temp)
        with temp.open("rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _evaluate(model, data, device, settings, path, *, compute_ce):
    if "training_target" in data.rows[0]:
        from evaluation.csat_student_rationale import evaluate_paired
        return evaluate_paired(model, data, device, settings, path, compute_ce)
    summary, predictions, details = evaluate_model(model, data, device,
        max_new_tokens=settings["max_new_tokens"], compute_ce=compute_ce)
    atomic_json(path, dict(manifest_sha256=data.digest, summary=summary, predictions=predictions, details=details))
    return summary


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_training(model, train, val, device, config, run, signature, *, resume=False):
    """One shuffled pass, one atomic cursor per update, VAL only. Return the selection."""
    settings = config["train"]
    if (settings["epochs"] != 1 or settings["micro_batch_size"] != 1 or settings["optimizer"] != "adamw"
            or settings["precision"] != "bf16" or settings["gradient_checkpointing"] is not True):
        raise ValueError("unsupported training configuration")
    accumulation = settings["gradient_accumulation_steps"]
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("invalid gradient accumulation")
    torch.manual_seed(settings["seed"])
    random.seed(settings["seed"])
    # The dedicated generator keeps the schedule independent of validation and checkpoint saves.
    order = list(range(len(train)))
    random.Random(settings["seed"]).shuffle(order)
    total = math.ceil(len(order) / accumulation)
    milestones = milestone_steps(total, config["evaluation"]["checkpoint_fractions"])
    train_ids = {r["id"] for r in train.rows}
    val_ids = {r["id"] for r in val.rows}
    if len(train_ids) != len(train) or len(val_ids) != len(val) or train_ids & val_ids:
        raise ValueError("duplicate or overlapping train/val IDs")
    run.mkdir(parents=True, exist_ok=True)
    setup = dict(signature=signature, train=train.digest, val=val.digest,
                 updates=total, validation_updates=milestones, train_config=settings,
                 evaluation_config=config["evaluation"])
    setup_path, path = run / "run.json", run / "latest.pt"
    if setup_path.exists():
        if not resume or json.loads(setup_path.read_text(encoding="utf-8")) != setup:
            raise ValueError("existing run requires --resume with the original configuration")
    else:
        if resume or path.exists():
            raise ValueError("no compatible run metadata to resume")
        atomic_json(setup_path, setup)
    model.set_stage("lora")
    optimizer = _optimizer(model, settings)
    policy = RoutingPolicy(ROUTING_CONFIG, device)
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["setup"] != setup:
            raise ValueError("resume checkpoint does not match run metadata")
        step = state["step"]
        if (not 0 <= step <= total or len(state["history"]) != step
                or state["examples"] != min(step * accumulation, len(order))
                or state["target_tokens"] != sum(m["target_tokens"] for m in state["history"])
                or sorted(state["validation"]) != [s for s in milestones if s <= step]
                or state["best_step"] != min(state["validation"], key=lambda s: selection_key(s, state["validation"][s]))):
            raise ValueError("resume checkpoint has an inconsistent optimizer or validation cursor")
        restore_adapter(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        _restore_rng(state["rng"], device)
    else:
        state = dict(setup=setup, step=-1, target_tokens=0, examples=0, seconds=0., train_seconds=0., val_seconds=0.,
                     peak_allocated_bytes=0, best_step=None, validation={}, history=[])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(state["step"] + 1, total + 1):
        _sync(device)
        start = time.perf_counter()
        if step:
            lr = lr_for_update(step, total, settings)
            for group in optimizer.param_groups:
                group["lr"] = lr
            indices = order[(step - 1) * accumulation: step * accumulation]
            metrics = train_update(model, train, indices, device, optimizer, config, policy)
            state["target_tokens"] += metrics["target_tokens"]
            state["examples"] += metrics["examples"]
            state["history"].append(dict(step=step, lr=lr, cumulative_target_tokens=state["target_tokens"], **metrics))
            _sync(device)
            state["train_seconds"] += time.perf_counter() - start
        if step in milestones:
            validation_start = time.perf_counter()
            summary = _evaluate(model, val, device, config["evaluation"], run / "val" / f"step-{step}.json", compute_ce=True)
            _sync(device)
            state["val_seconds"] += time.perf_counter() - validation_start
            state["validation"][step] = summary
            candidate = adapter_state(model)
            candidates = run / "adapters"
            candidates.mkdir(exist_ok=True)
            _save_state(candidates / f"step-{step}.pt", dict(step=step, setup=setup, adapter=candidate))
            best = state["best_step"]
            if best is None or selection_key(step, summary) < selection_key(best, state["validation"][best]):
                state["best_step"] = step
                state["best_adapter"] = candidate
        _sync(device)
        state["seconds"] += time.perf_counter() - start
        if device.type == "cuda":
            state["peak_allocated_bytes"] = max(state["peak_allocated_bytes"], torch.cuda.max_memory_allocated(device))
        state.update(step=step, adapter=adapter_state(model), optimizer=optimizer.state_dict(), rng=_rng(device))
        _save_state(path, state)
        atomic_json(run / "updates.json", state["history"])
        print(f"CSAT update {step}/{total}, target tokens {state['target_tokens']}", flush=True)
    # Also repairs human-readable outputs after interruption immediately after the final checkpoint.
    atomic_json(run / "updates.json", state["history"])
    selection = dict(selected_step=state["best_step"], validation=state["validation"],
                     actual_train_items=state["examples"], optimizer_updates=state["step"],
                     target_tokens=state["target_tokens"], compute_seconds=state["seconds"],
                     train_seconds=state["train_seconds"], validation_seconds=state["val_seconds"],
                     gpu_hours=state["seconds"] / 3600 if device.type == "cuda" else None,
                     peak_allocated_vram_gib=state["peak_allocated_bytes"] / 2**30 if device.type == "cuda" else None,
                     checkpoint_sha256=file_hash(path))
    atomic_json(run / "selection.json", selection)
    return selection


def run_pilot(model, train, device, config, run, signature):
    """Measure one real Train forward/backward and one answer-blind decoding step."""
    i = 0
    policy = RoutingPolicy(ROUTING_CONFIG, device)
    diagnostics = RoutingMetrics(device)
    torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    start = time.perf_counter()
    model.set_stage("lora")
    image, before, after, labels = train.batch(i, device, include_gold=True)
    _, prompt, response = train.parts(i, include_gold=True)
    n = train.valid_target_count(i)
    mask_len = before.size(1) + config["model"]["visual_tokens"] + len(prompt)
    if labels[0, :mask_len].ne(-100).any().item() or labels[0, mask_len:].tolist() != response:
        raise ValueError("pilot found invalid answer masking")
    image_shape, expanded_length = list(image.shape), labels.size(1)
    del image, before, after, labels
    ce = _step_loss(model, train, i, device, policy, n, 1, diagnostics)
    learned = [p for p in model.parameters() if p.requires_grad]
    if any(p.grad is None for p in learned):
        raise ValueError("pilot found a missing adapter gradient")
    norm = torch.nn.utils.clip_grad_norm_(learned, config["train"]["global_grad_clip_norm"], error_if_nonfinite=True)
    if norm.item() <= 0:
        raise ValueError("pilot found zero adapter gradients")
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        image, before, after = train.batch(i, device, include_gold=False)
        logits, _, _ = model(image, before, after)
        if not torch.isfinite(logits[0, -1]).all().item():
            raise ValueError("pilot found nonfinite inference logits")
        first = logits[0, -1].argmax().item()
    _sync(device)
    atomic_json(run / "pilot.json", dict(signature=signature, train_sha256=train.digest, item=train.rows[i]["id"],
        target_tokens=n, image_shape=image_shape, expanded_length=expanded_length, target_ce=ce / n,
        gradient_norm=norm.item(), optimizer_updates=0, first_greedy_token_id=first,
        seconds=time.perf_counter() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated(device)))


def run_test(args, model, tokenizer, device, config, signature):
    run = args.run
    # Verify locked selection BEFORE constructing a reader for Test.
    selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    setup = json.loads((run / "run.json").read_text(encoding="utf-8"))
    path = run / "latest.pt"
    if setup["signature"] != signature or file_hash(path) != selection["checkpoint_sha256"]:
        raise ValueError("incompatible experiment or selected checkpoint checksum")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if (state["setup"] != setup or state["step"] != setup["updates"] or state["best_step"] != selection["selected_step"]
            or state["best_step"] != min(state["validation"], key=lambda s: selection_key(s, state["validation"][s]))):
        raise ValueError("incomplete training or inconsistent selected checkpoint")
    out = run / "test"
    out.mkdir(exist_ok=True)
    lock_path, result_path = out / "lock.json", out / "summary.json"
    lock = dict(selected_step=state["best_step"], checkpoint_sha256=selection["checkpoint_sha256"],
                test_sha256=config["dataset"]["split_sha256"]["test"])
    if lock_path.exists():
        if json.loads(lock_path.read_text(encoding="utf-8")) != lock:
            raise ValueError("existing Test result belongs to a different selection")
        if result_path.exists():
            print(f"Test already completed: {result_path}", flush=True)
            return
        if not args.resume:
            raise ValueError("resume the interrupted locked Test with --resume")
    else:
        if args.resume:
            raise ValueError("no interrupted Test to resume")
        atomic_json(lock_path, lock)
    dataset = open_split(args.data, "test", tokenizer, config["dataset"])
    results = {}
    for name in ("unadapted", "selected"):
        if name == "selected" and state["best_step"] == 0:
            results[name] = results["unadapted"]
            evidence = json.loads((out / "unadapted.json").read_text(encoding="utf-8"))
            atomic_json(out / "selected.json", {**evidence, "identical_to": "unadapted"})
            continue
        evidence = out / f"{name}.json"
        if evidence.exists():
            previous = json.loads(evidence.read_text(encoding="utf-8"))
            if previous["manifest_sha256"] != dataset.digest:
                raise ValueError("incompatible partial Test evidence")
            results[name] = previous["summary"]
            continue
        if name == "selected":
            restore_adapter(model, state["best_adapter"])
        results[name] = _evaluate(model, dataset, device, config["evaluation"], evidence, compute_ce=False)
    atomic_json(result_path, dict(**lock, results=results))


@contextmanager
def exclusive_run(run):
    """An OS-released SQLite writer lock protects initial creation, updates and Test."""
    run.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(run / "writer.sqlite", timeout=0)) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError(f"cannot acquire the run lock: {run}") from exc
        try:
            yield
        finally:
            connection.rollback()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pilot", "train", "test"])
    parser.add_argument("--data", required=True, type=Path, help="extracted CSAT release directory")
    parser.add_argument("--checkpoint", required=True, type=Path, help="original C4 CP-5 Full SFT checkpoint")
    parser.add_argument("--tokenizer", required=True, type=Path, help="project SuperBPE tokenizer.json")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", action="store_true", help="continue interrupted training or locked Test")
    args = parser.parse_args()
    if args.action == "pilot" and args.resume:
        parser.error("pilot does not use --resume")
    with exclusive_run(args.run):
        start = time.perf_counter()
        completed = False
        try:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("the exam experiment requires a CUDA device with BF16 support")
            device = torch.device("cuda")
            config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
            if (config["model"]["image_size"], config["model"]["visual_tokens"], config["model"]["max_sequence_length"]) != (224, 49, 512):
                raise ValueError("image/sequence settings are incompatible with the C4 student")
            if config["evaluation"]["selection"] != "subject_macro_accuracy_pct":
                raise ValueError("unsupported model selection metric")
            seed = config["train"]["seed"]
            random.seed(seed)
            torch.manual_seed(seed)
            code = code_provenance()
            sources = code["source_sha256"]
            sources.update({f"evaluation/{p.name}": file_hash(p) for p in (ROOT / "evaluation").glob("*.py")})
            signature = dict(config_sha256=file_hash(args.config), routing_sha256=file_hash(ROUTING_CONFIG),
                             source_sha256=sources, torch=str(torch.__version__), cuda=torch.version.cuda,
                             packages={name: version(name) for name in ("numpy", "pillow", "tokenizers")},
                             gpu=torch.cuda.get_device_name(device), base=config["model"]["checkpoint_sha256"],
                             tokenizer=config["model"]["tokenizer_sha256"])
            record(args.run, "invocation", action=args.action, resume=args.resume, commit=code["commit"])
            model, tokenizer = load_model(args.checkpoint, args.tokenizer, config, device)
            if args.action == "test":
                run_test(args, model, tokenizer, device, config, signature)
            else:
                train = open_split(args.data, "train", tokenizer, config["dataset"])
                if args.action == "pilot":
                    run_pilot(model, train, device, config, args.run, signature)
                else:
                    val = open_split(args.data, "val", tokenizer, config["dataset"])
                    run_training(model, train, val, device, config, args.run, signature, resume=args.resume)
            completed = True
        except BaseException:
            record(args.run, "error", action=args.action, traceback=traceback.format_exc())
            raise
        finally:
            record(args.run, "invocation_end", action=args.action, completed=completed,
                   wall_seconds=time.perf_counter() - start)


if __name__ == "__main__":
    main()
