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
from data.multimodal import Samples, require_verified_data
from evaluation.artifacts import atomic_json
from models.decoder import Decoder
from models.lora import LoRAConfig, attach_lora, checkpoint_weights
from models.vision import VisionClassifier
from models.vlm import Student
from training.candidates import from_checkpoint
from training.config import VISION_VARIANTS, TrainingConfig
from training.language import runtime
from training.routing import ROUTING_CONFIG, RoutingMetrics, RoutingPolicy, backward_loss
from training.targets import cap_targets, target_loss
from training.vision import checkpoint, code_provenance, learning_rate, optimizer_for, record, write_json

CP = {"alignment": "cp-2", "joint": "cp-3", "sft": "cp-4", "extra_sft": "cp-5-sft", "lora": "cp-5-lora"}
PARENT = {"joint": "alignment", "sft": "joint", "extra_sft": "sft", "lora": "sft"}
STAGE_CONFIG = ROUTING_CONFIG.parents[1] / "multimodal/stages.json"


def approved_lora(settings):
    adapter = dict(settings["lora_adapter"])
    if adapter.pop("status") != "approved":
        raise ValueError("LoRA settings are proposed and require user approval before training")
    adapter["targets"] = tuple(adapter["targets"])
    return LoRAConfig(**adapter)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def compatible_setup(saved, current):
    # Git HEAD is provenance. The training source hashes in the same object
    # still bind execution to the actual Python code.
    def settings(info):
        code = dict(info["code"])
        code.pop("commit", None)
        info = {**info, "code": code}
        info.pop("resume_from", None)
        info.pop("resume_sha256", None)
        # Tuples such as AdamW betas become lists in run.json.
        return json.dumps(info, sort_keys=True, allow_nan=False)
    return settings(saved) == settings(current)


def save_summary(run, *, steps, targets, exposures, name, digest):
    atomic_json(run / "summary.json", dict(steps=steps, target_tokens=targets, exposures=exposures,
                                          checkpoint=name, checkpoint_sha256=digest))


def verify_resume(path, saved, info):
    parent_run = path.parent
    if not compatible_setup(saved["info"], info) or not compatible_setup(
            json.loads((parent_run / "run.json").read_text()), info):
        raise ValueError("incompatible resume checkpoint or run metadata")
    checksum = file_hash(path)
    valid = stamped = False
    log = parent_run / "metrics.jsonl"
    torn = None
    with log.open("rb") as stream:
        while line := stream.readline():
            offset = stream.tell() - len(line)
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if valid and not stream.read().strip():
                    torn = offset
                    break
                raise
            if event.get("step") == saved["step"] and event.get("target_tokens") == saved["targets"]:
                if event["event"] == "validation":
                    valid = True
                if event["event"] == "checkpoint" and event["path"] == path.name:
                    if event["sha256"] != checksum:
                        raise ValueError("resume checkpoint digest differs from the log")
                    stamped = True
            if stamped and valid:
                break
    if not valid:
        raise ValueError("no validation record for the checkpoint cursor")
    if saved.get("complete") and not stamped:
        # Recover the evidence for a terminal checkpoint published just before a
        # shutdown. Keep the interrupted bytes separately before replacing its stamp.
        if torn is not None:
            with log.open("rb+") as stream:
                stream.seek(torn)
                fragment = stream.read()
                (parent_run / "metrics-terminal-fragment.bin").write_bytes(fragment)
                stream.truncate(torn)
        with log.open("rb+") as stream:
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                stream.write(b"\n")
        record(parent_run,"checkpoint",step=saved["step"],target_tokens=saved["targets"],
               path=path.name,sha256=checksum)
    return checksum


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
    stage = args.stage
    settings = json.loads(STAGE_CONFIG.read_text())
    budget = settings[stage]
    adapter = approved_lora(settings) if stage == "lora" else None
    source_branch = stage in ("extra_sft", "lora")
    device = torch.device("cuda")
    env = runtime()
    torch.manual_seed(42)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    digest = file_hash(args.tokenizer)
    if require_verified_data(args.data)["tokenizer_sha256"] != digest:
        raise ValueError("tokenizer differs from the verified dataset")
    model, variant, parent = assemble(args, digest)
    source = Samples(args.data, stage, "train", tokenizer)
    val = Samples(args.data, stage, "val", tokenizer)
    if source.groups & val.groups or source.ids & val.ids:
        raise ValueError("train/VAL overlap")
    if budget != {"epochs": 1, "examples": len(source.rows)}:
        raise ValueError("stage example count differs from the approved one-epoch budget")
    schedule = source.schedule(args.steps)
    steps = math.ceil(len(schedule)/16)
    cfg = replace(TrainingConfig(), epochs=1, microbatch=1, accumulation=16, peak_lr=1e-5 if source_branch else 1e-4)
    val_steps = {math.ceil(steps * i / 20) for i in range(1,21)}
    policy = RoutingPolicy(args.routing, device)
    optimize_aux = stage != "alignment"
    update_routing_bias = optimize_aux and adapter is None
    if adapter:
        attach_lora(model.language, adapter, 42)
    model.to(device).set_stage(stage)
    optimizer = optimizer_for(model, cfg, trainable_only=bool(adapter))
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
    if source_branch:
        from data.cp5_source import verify_source
        audit = verify_source(args.data, args.tokenizer)
        all_ids = [source.rows[i]["id"] for i in source.question_order()]
        order_hash = hashlib.sha256(json.dumps(all_ids, ensure_ascii=False).encode("utf8")).hexdigest()
        if (audit["sha256"] != source.digest or audit["question_order_sha256"] != order_hash
                or audit["exposures_sha256"] != schedule_hash.hexdigest() or audit["exposures"] != len(schedule)
                or audit["target_tokens"] != sum(n for _, n in schedule) or audit["steps"] != steps
                or audit["tokenizer_sha256"] != digest):
            raise ValueError("CP-5 training data, question order or effective targets differ from the verified source")
        info.update(question_order_sha256=order_hash, adaptation="lora" if adapter else "full",
                    update_routing_bias=update_routing_bias,
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    total_parameters=sum(p.numel() for p in model.parameters()))
        if adapter:
            info["lora"] = asdict(adapter)
    start = targets = texts = 0
    resume_hash = None
    if args.resume:
        saved = load(args.resume)
        resume_hash = verify_resume(args.resume, saved, info)
        if saved["complete"]:
            if saved["step"] != steps or saved["targets"] != sum(n for _, n in schedule):
                raise ValueError("incomplete final checkpoint")
            save_summary(args.resume.parent, steps=steps, targets=saved["targets"],
                         exposures=len(schedule), name=args.resume.name, digest=resume_hash)
            return
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start, targets, texts = saved["step"], saved["targets"], saved["texts"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
    run = args.runs / f"{CP[stage]}-{uuid4().hex[:12]}"
    run.mkdir(parents=True)
    write_json(run / "run.json", {**info, "resume_from": str(args.resume.resolve()) if args.resume else None,
                                 "resume_sha256": resume_hash})
    if args.resume:
        record(run, "resume", step=start, target_tokens=targets, parent_sha256=resume_hash)
    print(run, flush=True)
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
        if update_routing_bias:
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
            checkpoint(run / (name+".pt"),dict(info=info, complete=complete, **checkpoint_weights(model, bool(adapter and complete)),
                       optimizer=optimizer.state_dict(), variant=variant, vision_config=asdict(model.vision.config), post_multiplier=model.vision.post_multiplier,
                       stage=stage,tokenizer=digest,targets=targets,texts=texts,step=step,
                       rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
            checkpoint_digest = file_hash(run / (name+".pt"))
            record(run, "checkpoint", step=step,target_tokens=targets,path=name+".pt",sha256=checkpoint_digest)
    save_summary(run, steps=steps, targets=targets, exposures=len(schedule), name=CP[stage]+".pt", digest=checkpoint_digest)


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
