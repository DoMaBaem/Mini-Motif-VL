"""Matched exam adaptation of pinned native VLM baselines."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace
import random
import sqlite3
import time

import torch
from torch import nn
from torch.nn import functional as F
import transformers
import yaml

from training.exam_rationale import ARCHIVE_SHA, GENERATION_LIMIT, attach_release, parse_response
from data.language import file_hash
from evaluation.artifacts import atomic_json
from evaluation.csat import score
from evaluation.csat_external import MODELS, NativeGenerator
from training.exam_sft import (DEFAULT_CONFIG, _optimizer, _rng, _restore_rng, _save_state,
                               lr_for_update, milestone_steps, open_split, selection_key)


class AttentionAdapter(nn.Module):
    """Keep native BF16 weights and biases frozen and both optimized factors in FP32."""
    def __init__(self, layer, settings):
        super().__init__()
        self.base = layer
        rank = settings["rank"]
        self.scale = settings["alpha"] / rank
        self.a = nn.Parameter(torch.empty(rank, layer.in_features, device=layer.weight.device))
        self.b = nn.Parameter(torch.zeros(layer.out_features, rank, device=layer.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.register_buffer("merged", None, persistent=False)

    def train(self, mode=True):
        self.merged = None
        return super().train(mode)

    def forward(self, x):
        if not self.training and not torch.is_grad_enabled():
            if self.merged is None:
                self.merged = (self.base.weight.float() + (self.b @ self.a) * self.scale).to(x.dtype)
            return F.linear(x, self.merged, self.base.bias)
        return self.base(x) + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale


def install(generator, key, settings):
    model = generator.model
    model.requires_grad_(False)
    decoder = model.model.text_model if key == "smol" else model.model.language_model
    if settings["dropout"] != 0:
        raise ValueError("Expected dropout-free exam adapters")
    for layer in decoder.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            linear = getattr(layer.self_attn, name)
            if not isinstance(linear, nn.Linear):
                raise TypeError(name)
            setattr(layer.self_attn, name, AttentionAdapter(linear, settings))
    decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return {n: p for n,p in model.named_parameters() if p.requires_grad}


class LastSiglipFeature(nn.Module):
    """VARCO requests only SigLIP's final pre-layernorm encoder output."""
    def __init__(self, tower):
        super().__init__()
        self.vision = tower.vision_model

    def forward(self, pixel_values, *, output_hidden_states):
        if output_hidden_states is not True:
            raise ValueError("Expected the native VARCO feature selection path")
        patches = self.vision.embeddings(pixel_values)
        last = self.vision.encoder(inputs_embeds=patches).last_hidden_state
        return SimpleNamespace(hidden_states=(last,))


@torch.inference_mode()
def reduce_varco_vision_memory(generator, dataset):
    native = generator.model.model
    if generator.model.config.vision_feature_layer != -1:
        raise ValueError("Last-layer optimization incompatible with vision configuration")
    original = native.vision_tower
    lean = LastSiglipFeature(original)
    with dataset.load_image(0) as image:
        prompt = generator.inputs(image, dataset.rows[0]["prompt"])
    tiles = prompt["pixel_values"].reshape(-1, *prompt["pixel_values"].shape[-3:])[:2]
    expected = original(tiles, output_hidden_states=True).hidden_states[-1]
    observed = lean(tiles, output_hidden_states=True).hidden_states[-1]
    if not torch.equal(expected, observed):
        raise ValueError("Native and reduced-memory SigLIP features differ")
    native.vision_tower = lean
    print("Verified exact native SigLIP feature parity on two real image tiles", flush=True)


def responses(generator, ds):
    tok = generator.processor.tokenizer
    stop_ids = generator.model.generation_config.eos_token_id
    eos = tok.eos_token_id
    if eos is None or eos not in (stop_ids if isinstance(stop_ids, list) else [stop_ids]):
        raise ValueError("Tokenizer response terminator must be a native generation stop token")
    return [tok.encode(r.get("training_target", r["answer"]), add_special_tokens=False) + [eos] for r in ds.rows]


def response_loss(model, prompt, ids):
    # The unchanged native prompt ends at the assistant prefix. Predict each target from its predecessor.
    targets = torch.tensor([ids], device=prompt["input_ids"].device)
    inputs = dict(prompt)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], targets[:, :-1]], dim=1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(targets[:, :-1])], dim=1)
    logits = model(**inputs, use_cache=False, logits_to_keep=len(ids)).logits
    if logits.shape[:2] != targets.shape:
        raise ValueError("Native logit slice did not cover exactly the answer and EOS")
    return F.cross_entropy(logits[0].float(), targets[0], reduction="sum")


def weights(params):
    return {k: p.detach().cpu().clone() for k,p in params.items()}


@torch.no_grad()
def restore(params, saved):
    if params.keys() != saved.keys():
        raise ValueError("Adapter names differ")
    for k,p in params.items():
        p.copy_(saved[k])


@torch.inference_mode()
def evaluate(generator, ds, targets, output, baseline=None):
    generator.model.eval()
    paired = "training_target" in ds.rows[0]
    raw_rows = []
    predictions = []
    total_ce = 0.
    for i,row in enumerate(ds.rows):
        with ds.load_image(i) as image:
            prompt = generator.inputs(image, row["prompt"])
        if baseline is None or i % 97 == 0:
            options = {}
            if paired and targets is not None:
                # Selection uses only the first line. Greedy stopping preserves that prefix.
                options = dict(stop_strings=["\n"], tokenizer=generator.processor.tokenizer)
            answer, stats = generator.prediction(prompt, **options)
            if paired:
                raw = answer
                answer, rationale = parse_response(raw, row["answer_type"])
                raw_rows.append(dict(id=row["id"], raw=raw, rationale=rationale, **stats))
            if baseline is not None and answer != baseline[i]["prediction"]:
                raise ValueError(f"Step zero differs from archived response for {row['id']}")
        else:
            answer = baseline[i]["prediction"]
        predictions.append(dict(id=row["id"], prediction=answer, status="ok"))
        if targets is not None:
            total_ce += response_loss(generator.model, prompt, targets[i]).item()
        if (i+1)%100 == 0:
            print(f"{output.stem} {i+1}/{len(ds)}",flush=True)
    summary, details = score(ds.rows, predictions)
    if targets is not None:
        count = sum(map(len, targets))
        summary.update(target_ce=total_ce/count, target_tokens=count)
        if not math.isfinite(summary["target_ce"]):
            raise ValueError("Nonfinite validation loss")
    summary["valid_answer_counts"] = dict(Counter(r["normalized"] for r in details if r["valid"]))
    atomic_json(output, dict(manifest_sha256=ds.digest, summary=summary, details=details, **({"outputs":raw_rows} if paired else {})))
    return summary


def run(args):
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    s = cfg["train"]
    seed = s["seed"]
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    torch.manual_seed(seed)
    random.seed(seed)
    gen = NativeGenerator(args.model, device, torch.bfloat16)
    params = install(gen, args.model, cfg["model"]["adapter"])
    train = open_split(args.data, "train", None, cfg["dataset"])
    val = open_split(args.data, "val", None, cfg["dataset"])
    if args.model == "varco":
        reduce_varco_vision_memory(gen, train)
    paired = args.rationale_archive is not None
    if paired:
        gen.generation_limit = GENERATION_LIMIT
        attach_release(train, args.rationale_archive, "train")
        attach_release(val, args.rationale_archive, "val")
    tr_ids, va_ids = responses(gen, train), responses(gen, val)
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    acc = s["gradient_accumulation_steps"]
    steps = math.ceil(len(order)/acc)
    milestones = milestone_steps(steps, cfg["evaluation"]["checkpoint_fractions"])
    run = args.output / args.model
    reference = Path("runs/csat-external") / args.model / "val"
    base = [json.loads(line) for line in (reference / "predictions.jsonl").read_text().splitlines()]
    manifest = json.loads((reference/"manifest.json").read_text())
    if (manifest["revision"] != MODELS[args.model][1] or manifest["split_sha256"] != val.digest
            or manifest["transformers"] != transformers.__version__
            or [r["id"] for r in base] != [r["id"] for r in val.rows] or any(r["status"]!="ok" for r in base)):
        raise ValueError("Incompatible Val baseline")
    signature = dict(model=MODELS[args.model], config=file_hash(DEFAULT_CONFIG),
                     code=file_hash(Path(__file__)), native=file_hash(Path("evaluation/csat_external.py")),
                     train=train.digest,val=val.digest, order=sha256("\n".join(train.rows[i]["id"] for i in order).encode()).hexdigest(),
                     steps=steps,milestones=milestones,seed=seed,torch=str(torch.__version__),
                     transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                     target_tokens=sum(map(len,tr_ids)), trainable=sum(p.numel() for p in params.values()),
                     baseline=file_hash(reference/"predictions.jsonl"))
    if paired:
        base = None
        signature.update(archive=ARCHIVE_SHA, generation_limit=GENERATION_LIMIT,
                         paired_code=file_hash(Path("training/exam_rationale.py")), baseline=None)
    signature["model"] = list(signature["model"])
    file = run / "run.json"
    if file.exists() and json.loads(file.read_text()) != signature:
        raise ValueError("Run signature changed")
    atomic_json(file,signature)
    print(json.dumps(signature),flush=True)
    opt = _optimizer(gen.model,s)
    state_path = run/"latest.pt"
    state = dict(step=-1,validation={},history=[],train_seconds=0.,val_seconds=0.,peak_bytes=0)
    if state_path.exists():
        state = torch.load(state_path,map_location="cpu",weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Incompatible checkpoint")
        restore(params,state.pop("adapter"))
        opt.load_state_dict(state.pop("optimizer"))
        _restore_rng(state.pop("rng"),device)
    torch.cuda.reset_peak_memory_stats()
    for step in range(state["step"]+1,steps+1):
        if step:
            started = time.perf_counter()
            gen.model.train()
            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:
                group["lr"] = lr_for_update(step,steps,s)
            indices = order[(step-1)*acc:step*acc]
            count = sum(len(tr_ids[i]) for i in indices)
            loss_sum = 0.
            for i in indices:
                with train.load_image(i) as image:
                    prompt = gen.inputs(image,train.rows[i]["prompt"])
                loss = response_loss(gen.model,prompt,tr_ids[i])
                (loss/count).backward()
                loss_sum += loss.item()
            if any(p.grad is None for p in params.values()):
                raise ValueError("Missing adapter gradient")
            norm = nn.utils.clip_grad_norm_(params.values(),s["global_grad_clip_norm"],error_if_nonfinite=True).item()
            if step==1 and norm==0:
                raise ValueError("Zero first update")
            opt.step()
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-started
            state["train_seconds"]+=elapsed
            state["history"].append(dict(step=step,examples=len(indices),target_tokens=count,
                                         ce=loss_sum/count,lr=opt.param_groups[0]["lr"],grad_norm=norm,seconds=elapsed))
            print(f"update {step}/{steps} loss {loss_sum/count:.5f} seconds {elapsed:.2f}",flush=True)
        if step in milestones:
            started=time.perf_counter()
            summary=evaluate(gen,val,va_ids,run/"val"/f"step-{step}.json", base if step==0 else None)
            state["validation"][step]=summary
            _save_state(run/f"adapter-{step}.pt",weights(params))
            state["val_seconds"]+=time.perf_counter()-started
            print("Val",step,summary["subject_macro_accuracy_pct"],flush=True)
        state.update(step=step,peak_bytes=max(state["peak_bytes"],torch.cuda.max_memory_allocated()))
        _save_state(state_path,dict(**{k:v for k,v in state.items() if k!="signature"},signature=signature,
                                    adapter=weights(params),optimizer=opt.state_dict(),rng=_rng(device)))
    best=min(milestones,key=lambda n:selection_key(n,state["validation"][n]))
    chosen=run/f"adapter-{best}.pt"
    if sum(r["examples"] for r in state["history"]) != len(train) or sum(r["target_tokens"] for r in state["history"])!=signature["target_tokens"]:
        raise ValueError("Incomplete training exposure")
    selection=dict(selected_step=best,adapter_sha256=file_hash(chosen),train_items=len(train),
                   **{k:state[k] for k in ("train_seconds","val_seconds","peak_bytes","validation")})
    atomic_json(run/"selection.json",selection)
    if not (run/"test.json").exists():
        restore(params,torch.load(chosen,map_location="cpu",weights_only=True))
        test=open_split(args.data,"test",None,cfg["dataset"])
        if paired:
            attach_release(test, args.rationale_archive, "test")
        summary=evaluate(gen,test,None,run/"test.json")
        print("Test",best,summary["subject_macro_accuracy_pct"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,choices=MODELS)
    parser.add_argument("--rationale-archive",type=Path)
    parser.add_argument("--data",type=Path,default=Path("data-cache/csat-2022-2026"))
    parser.add_argument("--output",type=Path,default=Path("runs/csat-external-lora"))
    args=parser.parse_args()
    folder=args.output/args.model
    folder.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(folder/"writer.sqlite",timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        run(args)
