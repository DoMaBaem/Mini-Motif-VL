"""Train CP-2 through CP-5 from verified precursor checkpoints."""
import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

import torch
from tokenizers import Tokenizer

from data.language import file_hash, require_final_cp1
from data.multimodal import Samples
from models.decoder import Decoder
from models.vision import VisionClassifier
from models.vlm import Student
from training.candidates import from_checkpoint
from training.config import VISION_VARIANTS, TrainingConfig
from training.language import runtime
from training.routing import ROUTING_CONFIG, RoutingMetrics, RoutingPolicy, backward_loss
from training.targets import cap_targets, target_loss
from training.vision import checkpoint, code_provenance, learning_rate, optimizer_for, record, write_json

CP = {"alignment": "cp-2", "joint": "cp-3", "sft": "cp-4", "extra_sft": "cp-5-sft", "kd": "cp-5-kd"}
PARENT = {"joint": "alignment", "sft": "joint", "extra_sft": "sft", "kd": "sft"}


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def assemble(args, tokenizer_hash):
    if args.stage == "alignment":
        lm, vis = load(args.language), load(args.vision)
        require_final_cp1(lm)
        if vis["step"] != vis["full_steps"]:
            raise ValueError("alignment requires completed CP-1 language and vision")
        if lm["provenance"]["data"]["tokenizer_sha256"] != tokenizer_hash:
            raise ValueError("CP-1 tokenizer mismatch")
        spec = vis["provenance"]["config"]["model"]
        config = from_checkpoint(spec)
        variant = vis["provenance"].get("variant") or next(k for k,v in VISION_VARIANTS.items() if v == config)
        vision = VisionClassifier(config, 42, True)
        vision.load_state_dict(vis["model"])
        vision.encoder.post_multiplier = vis.get("post_multiplier", 2.0)
        language = Decoder()
        language.load_state_dict(lm["model"])
        student = Student(vision.encoder, language)
        parent = {"vision": file_hash(args.vision), "language": file_hash(args.language)}
    else:
        prev = load(args.parent)
        if prev["stage"] != PARENT[args.stage] or not prev["complete"] or prev["tokenizer"] != tokenizer_hash:
            raise ValueError("incompatible stage parent")
        variant = prev["variant"]
        config = from_checkpoint(prev["vision_config"]) if "vision_config" in prev else VISION_VARIANTS[variant]
        vision = VisionClassifier(config, 42, True)
        student = Student(vision.encoder, Decoder())
        student.vision.post_multiplier = prev["post_multiplier"]
        student.load_state_dict(prev["model"])
        parent = {"parent": file_hash(args.parent)}
    return student, variant, parent


@torch.inference_mode()
def evaluate(model, data, device, policy=None):
    diagnostics = RoutingMetrics(device) if policy else None
    groups = {}
    model.eval()
    for i,row in enumerate(data.rows):
        image, before, after, labels = data.batch(i, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if diagnostics:
                logits, aux, counts, entropy = model(image, before, after, routing_stats=True)
                diagnostics.add(counts, entropy, aux * policy.weights)
            else:
                logits, _, _ = model(image, before, after)
            ce, n = target_loss(logits, labels)
        group = groups.setdefault(row["task"], [0.0, 0])
        group[0] += ce.item()
        group[1] += n.item()
    task_ce = sum(x[0] for x in groups.values()) / sum(x[1] for x in groups.values())
    return {"ce": task_ce, "task_ce": task_ce, **(diagnostics.report() if diagnostics else {}),
            "by_task": {k: {"ce": s/n, "targets":n} for k,(s,n) in groups.items()}}


def train(args):
    device = torch.device("cuda")
    env = runtime()
    torch.manual_seed(42)
    stage = args.stage
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    digest = file_hash(args.tokenizer)
    model, variant, parent = assemble(args, digest)
    source = Samples(args.data, stage, "train", tokenizer)
    val = Samples(args.data, stage, "val", tokenizer)
    if source.groups & val.groups or source.ids & val.ids:
        raise ValueError("train/VAL overlap")
    if source.paired:
        sft = Samples(args.data, "sft", "train", tokenizer)
        if sft.keys & source.keys or sft.ids & source.ids:
            raise ValueError("CP-4 questions reused in CP-5")
    budgets = json.loads((ROUTING_CONFIG.parents[1] / "multimodal/stages.json").read_text())
    budget = budgets[stage]
    if source.paired:
        if budget["budget"] != "matched_effective_targets":
            raise ValueError("expected matched CP-5 target-token budget")
    elif budget != {"epochs": 1, "examples": len(source.rows)}:
        raise ValueError("stage example count differs from the approved one-epoch budget")
    schedule = source.schedule(args.steps)
    steps = math.ceil(len(schedule)/16)
    if source.paired and args.steps is not None:
        raise ValueError("CP-5 step count is derived from matched target budget")
    cfg = replace(TrainingConfig(), microbatch=1, accumulation=16, peak_lr=1e-5 if source.paired else 1e-4)
    val_steps = {math.ceil(steps * i / 20) for i in range(1,21)}
    policy = RoutingPolicy(args.routing, device)
    optimize_aux = stage != "alignment"
    model.to(device).set_stage(stage)
    optimizer = optimizer_for(model, cfg)
    run = args.runs / f"{CP[stage]}-{uuid4().hex[:12]}"
    run.mkdir(parents=True)
    schedule_hash = hashlib.sha256()
    for index, count in schedule:
        record_id = json.dumps([source.rows[index]["id"], count], ensure_ascii=False)
        schedule_hash.update((record_id+"\n").encode())
    lr_hash = hashlib.sha256()
    for update in range(1,steps+1):
        lr_hash.update((learning_rate(update,steps,cfg).hex()+"\n").encode())
    connector_hash = None
    if stage == "alignment":
        initial = hashlib.sha256()
        for name, tensor in sorted(model.connector.state_dict().items()):
            initial.update(name.encode() + b"\x00")
            initial.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        connector_hash = initial.hexdigest()
    info = dict(stage=stage, variant=variant, tokenizer=digest, parent=parent, environment=env,
                ordered_exposures_sha256=schedule_hash.hexdigest(), lr_schedule_sha256=lr_hash.hexdigest(),
                initial_connector_sha256=connector_hash,
                train=source.digest, val=val.digest, code=code_provenance(), steps=steps, seed=42,
                routing=json.loads(args.routing.read_text()), stage_budget=budget,
                scheduler=asdict(cfg), optimize_aux=optimize_aux)
    write_json(run / "run.json",info)
    print(run, flush=True)
    start = targets = texts = 0
    if args.resume:
        saved = load(args.resume)
        if saved["info"] != info or saved["complete"]:
            raise ValueError("incompatible resume checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start, targets, texts = saved["step"], saved["targets"], saved["texts"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
    for step in range(start+1,steps+1):
        batch = schedule[(step-1)*16:step*16]
        denominator = sum(n for _,n in batch)
        diagnostics = RoutingMetrics(device)
        optimizer.zero_grad(set_to_none=True)
        lr = learning_rate(step,steps,cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr
        tick = time.perf_counter()
        ce_sum = 0.0
        for index, effective in batch:
            image, before, after, labels = source.batch(index,device)
            labels = cap_targets(labels,effective)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux, routed, entropy = model(image,before,after,routing_stats=True)
                ce, n = target_loss(logits,labels)
                if n.item() != effective:
                    raise RuntimeError("target accounting mismatch")
                weighted = aux * policy.weights
                loss = backward_loss(ce, denominator, weighted.sum(), len(batch)) if optimize_aux else ce / denominator
            loss.backward()
            ce_sum += ce.detach().item()
            diagnostics.add(routed, entropy, weighted)
            texts += before.numel()+after.numel()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        if optimize_aux:
            policy.update(model.language,diagnostics.counts)
        targets += denominator
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-tick
        exposures = min(step*16,len(schedule))
        record(run,"train",step=step,ce=ce_sum/denominator,task_ce=ce_sum/denominator, **diagnostics.report(),
               optimize_aux=optimize_aux,
               lr=lr,grad_norm=norm.item(),question_exposures=exposures,patch_tokens=196*exposures,
               merged_tokens=49*exposures,text_tokens=texts,target_tokens=targets,seconds=elapsed,
               targets_per_second=denominator/elapsed,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if step in val_steps:
            record(run,"validation",step=step,target_tokens=targets,**evaluate(model,val,device,policy))
            model.set_stage(stage)
            complete = step == steps
            name = CP[stage] if complete else f"step-{step:06d}"
            checkpoint(run / (name+".pt"),dict(info=info, complete=complete, model=model.state_dict(),
                       optimizer=optimizer.state_dict(), variant=variant, vision_config=asdict(model.vision.config), post_multiplier=model.vision.post_multiplier,
                       stage=stage,tokenizer=digest,targets=targets,texts=texts,step=step,
                       rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
    write_json(run / "summary.json",dict(steps=steps,target_tokens=targets,exposures=len(schedule),checkpoint=CP[stage]+".pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",required=True,choices=CP)
    p.add_argument("--routing",type=Path,default=ROUTING_CONFIG)
    for arg in ("data","tokenizer","vision","language","parent","resume"):
        p.add_argument("--"+arg,type=Path,required=arg in ("data","tokenizer"))
    p.add_argument("--steps",type=int)
    p.add_argument("--runs",type=Path,default=Path("runs"))
    args = p.parse_args()
    if args.stage == "alignment" and not (args.vision and args.language):
        p.error("alignment requires --vision and --language")
    if args.stage != "alignment" and not (args.routing and args.parent):
        p.error("this stage requires --routing and --parent")
    train(args)
