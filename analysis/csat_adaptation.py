"""Verify the native exam runs against the released examples and saved optimizer history."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

import torch

from analysis.csat_comparison import verified_score
from data.language import file_hash
from evaluation.artifacts import atomic_json
from evaluation.csat import read_rows
from evaluation.csat_external import MODELS
from training.exam_sft import selection_key


def read(path):
    return json.loads(path.read_text())


def report(key, data, run, baseline):
    meta = read(run / "run.json")
    selection = read(run / "selection.json")
    state = torch.load(run / "latest.pt", weights_only=False, map_location="cpu")
    train = read_rows(data / "train.jsonl")
    indices = list(range(len(train)))
    random.Random(42).shuffle(indices)
    order = sha256("\n".join(train[i]["id"] for i in indices).encode()).hexdigest()
    history = state["history"]
    if (state["signature"] != meta or meta["model"][0] != baseline["manifest"]["model"]
            or meta["model"][1] != baseline["manifest"]["revision"]
            or state["step"] != 74 or list(state["validation"]) != [0, 19, 37, 56, 74]
            or [x["step"] for x in history] != list(range(1, 75))
            or meta["order"] != order or sum(x["examples"] for x in history) != len(train)
            or sum(x["target_tokens"] for x in history) != meta["target_tokens"]
            or history[-1]["examples"] != 2 or abs(history[-1]["lr"] - 1e-6) > 1e-15):
        raise ValueError(f"{key}: training provenance or budget mismatch")

    val_path = data / "val.jsonl"
    val_gold = read_rows(val_path)
    val_digest = file_hash(val_path)
    val = {}
    for step, summary in state["validation"].items():
        path = run / "val" / f"step-{step}.json"
        verified = verified_score(path, val_gold, val_digest)
        if any(verified[k] != summary[k] for k in verified):
            raise ValueError(f"{key}: validation summary mismatch at {step}")
        val[step] = dict(ce=summary["target_ce"], macro=verified["subject_macro_accuracy_pct"],
                         correct=verified["overall"]["correct"], valid=verified["overall"]["valid_answers"],
                         sha256=file_hash(path))
    best = min(val, key=lambda step: selection_key(step, state["validation"][step]))
    adapter_hash = file_hash(run / f"adapter-{best}.pt")
    if best != selection["selected_step"] or adapter_hash != selection["adapter_sha256"]:
        raise ValueError(f"{key}: selected adapter mismatch")

    test_path = data / "test.jsonl"
    test_gold, test_digest = read_rows(test_path), file_hash(test_path)
    if baseline["manifest"]["split_sha256"] != test_digest:
        raise ValueError(f"{key}: baseline test split mismatch")
    before = verified_score(baseline["scores"], test_gold, test_digest)
    after = verified_score(run / "test.json", test_gold, test_digest)
    before_items = {r["id"]: r for r in read_rows(baseline["scores"] / "items.jsonl")}
    after_items = {r["id"]: r for r in read(run / "test.json")["details"]}
    paired = dict(newly_correct=sum(r["correct"] and not before_items[k]["correct"] for k, r in after_items.items()),
                  lost_correct=sum(r["correct"] and not after_items[k]["correct"] for k, r in before_items.items()),
                  both_correct=sum(r["correct"] and before_items[k]["correct"] for k, r in after_items.items()))
    return dict(training=meta, selected=best, adapter_sha256=adapter_hash, validation=val, history=history,
                train_seconds=state["train_seconds"], val_seconds=state["val_seconds"], peak_bytes=state["peak_bytes"],
                before=before, after=after, paired=paired,
                before_hist=dict(Counter(r["normalized"] for r in before_items.values() if r["valid"])),
                after_hist=dict(Counter(r["normalized"] for r in after_items.values() if r["valid"])),
                test_sha256=test_digest, before_outputs_sha256=file_hash(baseline["scores"] / "items.jsonl"),
                after_outputs_sha256=file_hash(run / "test.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--data", type=Path, default=Path("data-cache/csat-2022-2026/dataset"))
    parser.add_argument("--runs", type=Path, default=Path("runs/csat-external-lora"))
    parser.add_argument("--baselines", type=Path, default=Path("runs/csat-external"))
    parser.add_argument("--output", type=Path, default=Path("results/csat-adapted-20261203"))
    args = parser.parse_args()
    ref = args.baselines / args.model / "test"
    result = report(args.model, args.data, args.runs / args.model,
                    dict(manifest=read(ref / "manifest.json"), scores=ref / "scores"))
    atomic_json(args.output / f"{args.model}.json", result)
    print(args.model, result["selected"], result["after"]["subject_macro_accuracy_pct"], result["paired"])
