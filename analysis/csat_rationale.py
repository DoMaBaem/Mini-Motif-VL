"""Evaluate the previous answer-only adapter under the paired prompt and audit both runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import torch
import yaml

from analysis.csat_comparison import verified_score
from data.language import file_hash
from evaluation.artifacts import atomic_json
from evaluation.csat import normalize, score, read_rows
from evaluation.csat_external import MODELS, NativeGenerator
from training.exam_rationale import ARCHIVE_SHA, GENERATION_LIMIT, attach_release, parse_response
from training.exam_sft import DEFAULT_CONFIG, open_split, selection_key
from training.external_exam_lora import evaluate, install, reduce_varco_vision_memory, restore


def read(path):
    return json.loads(path.read_text())


def ngram_f1(prediction, reference):
    def bigrams(s):
        s = "".join(s.split())
        return Counter(zip(s, s[1:]))
    p, r = bigrams(prediction), bigrams(reference)
    return 2 * sum((p & r).values()) / max(1, p.total() + r.total())


def audit(path, ds, references):
    obj = read(path)
    if obj["manifest_sha256"] != ds.digest or [r["id"] for r in obj["outputs"]] != [r["id"] for r in ds.rows]:
        raise ValueError("Test identities differ")
    predictions, overlap = [], []
    rationale_count = joint = capped = 0
    for row, output in zip(ds.rows, obj["outputs"]):
        ans, exp = parse_response(output["raw"], row["answer_type"])
        predictions.append(dict(id=row["id"], prediction=ans))
        rationale_count += bool(exp)
        joint += bool(exp) and ans in row["accepted_answers"]
        capped += output["generated_tokens"] >= GENERATION_LIMIT
        overlap.append(ngram_f1(exp, references[row["id"]]))
    summary, items = score(ds.rows, predictions)
    if items != obj["details"] or any(summary[k] != obj["summary"][k] for k in summary):
        raise ValueError("Raw predictions disagree with saved scores")
    return dict(summary=summary, rationale_count=rationale_count, joint=joint, at_cap=capped,
                mean_char_bigram_f1=sum(overlap)/len(overlap), output_sha256=file_hash(path)), items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/csat-rationale-20261207/qwen"))
    p.add_argument("--prior", type=Path, default=Path("runs/csat-external-lora/qwen"))
    p.add_argument("--data", type=Path, default=Path("data-cache/csat-2022-2026"))
    p.add_argument("--archive", type=Path, default=Path("data-cache/csat_vlm_answer_and_rationale_1950.zip"))
    p.add_argument("--output", type=Path, default=Path("results/csat-rationale-20261207/report.json"))
    args = p.parse_args()
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    sel = read(args.run / "selection.json")
    prior = read(args.prior / "selection.json")
    meta = read(args.run / "run.json")
    old = read(args.prior / "run.json")
    key_name = next(k for k, v in MODELS.items() if list(v) == meta["model"])
    for key in ("model", "order", "config", "train", "val", "steps", "milestones", "trainable", "seed"):
        if meta[key] != old[key]:
            raise ValueError(f"Unmatched training condition: {key}")
    for s, folder in ((sel, args.run), (prior, args.prior)):
        if file_hash(folder / f"adapter-{s['selected_step']}.pt") != s["adapter_sha256"]:
            raise ValueError("Selected adapter hash mismatch")
    metrics = sel["validation"]
    if min(map(int, metrics), key=lambda i:selection_key(i, metrics[str(i)])) != sel["selected_step"]:
        raise ValueError("Selection mismatch")
    state = torch.load(args.run / "latest.pt", weights_only=False, map_location="cpu")
    history = state["history"]
    if (state["signature"] != meta or [r["step"] for r in history] != list(range(1,75))
            or sum(r["examples"] for r in history) != 1170
            or sum(r["target_tokens"] for r in history) != meta["target_tokens"]):
        raise ValueError("Budget mismatch")
    val_path = args.data / "dataset/val.jsonl"
    for step in meta["milestones"]:
        checked = verified_score(args.run / "val" / f"step-{step}.json", read_rows(val_path), meta["val"])
        if checked["subject_macro_accuracy_pct"] != metrics[str(step)]["subject_macro_accuracy_pct"]:
            raise ValueError("Val score mismatch")
    ds = open_split(args.data, "test", None, cfg["dataset"])
    attach_release(ds, args.archive, "test")
    with ZipFile(args.archive) as z:
        refs = {r["id"]:r["rationale"] for r in map(json.loads,z.read("dataset/test.jsonl").splitlines())}
    control_file = args.run / "control-test.json"
    final_file = args.run / "trained-final-test.json"
    report_final = sel["selected_step"] == 0
    if not control_file.exists() or (report_final and not final_file.exists()):
        gen = NativeGenerator(key_name,torch.device("cuda"),torch.bfloat16)
        gen.generation_limit = GENERATION_LIMIT
        params = install(gen,key_name,cfg["model"]["adapter"])
        if key_name == "varco":
            train = open_split(args.data, "train", None, cfg["dataset"])
            reduce_varco_vision_memory(gen, train)
        if report_final and not final_file.exists():
            restore(params,torch.load(args.run/"adapter-74.pt",weights_only=True,map_location="cpu"))
            evaluate(gen,ds,None,final_file)
        restore(params,torch.load(args.prior/f"adapter-{prior['selected_step']}.pt",weights_only=True,map_location="cpu"))
        if not control_file.exists():
            evaluate(gen,ds,None,control_file)
    original = verified_score(args.prior/"test.json", ds.rows, ds.digest)
    control, a = audit(control_file, ds, refs)
    paired, b = audit(args.run/"test.json", ds, refs)
    report = dict(model=meta, archive_sha256=ARCHIVE_SHA, selected=sel["selected_step"], adapter_sha256=sel["adapter_sha256"],
                  prior_adapter_sha256=prior["adapter_sha256"], train_seconds=sel["train_seconds"], val_seconds=sel["val_seconds"],
                  peak_bytes=sel["peak_bytes"], history=history, validation={k:dict(macro=v["subject_macro_accuracy_pct"],
                  ce=v["target_ce"]) for k,v in metrics.items()}, original_answer_only=original, answer_only_same_prompt=control,
                  answer_and_rationale=paired, newly_correct=sum(not x["correct"] and y["correct"] for x,y in zip(a,b)),
                  lost_correct=sum(x["correct"] and not y["correct"] for x,y in zip(a,b)))
    if report_final:
        report["trained_final"], _ = audit(final_file,ds,refs)
    atomic_json(args.output,report)
    print("Verified",args.output,flush=True)


if __name__=="__main__":
    main()
