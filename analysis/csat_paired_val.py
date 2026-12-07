"""Measure the selected answer-only control with the same two-line Val prompt."""
import argparse
import json
from pathlib import Path

import torch
import yaml

from data.language import file_hash
from evaluation.csat import score
from evaluation.csat_external import NativeGenerator
from evaluation.csat_student_rationale import evaluate_paired
from training.exam_rationale import GENERATION_LIMIT, attach_release, parse_response
from training.exam_sft import DEFAULT_CONFIG, load_model, open_split, restore_adapter
from training.external_exam_lora import evaluate, install, reduce_varco_vision_memory, responses, restore


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_first_line(path, dataset):
    record = read(path)
    outputs = record["outputs"]
    if (record["manifest_sha256"] != dataset.digest
            or [row["id"] for row in outputs] != [row["id"] for row in dataset.rows]):
        raise ValueError(f"Unexpected Val identities in {path}")
    predictions = []
    for row, output in zip(dataset.rows, outputs):
        answer, _ = parse_response(output["raw"], row["answer_type"])
        predictions.append({"id": row["id"], "prediction": answer})
    summary, details = score(dataset.rows, predictions)
    if details != record["details"] or any(record["summary"][k] != v for k, v in summary.items()):
        raise ValueError(f"First-line scores differ from archived evaluation in {path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("c4", "smol", "varco", "qwen"))
    parser.add_argument("--output", type=Path, required=True, help="New raw prediction JSON")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file to preserve the existing raw predictions.")
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    torch.manual_seed(cfg["train"]["seed"])
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The study uses CUDA BF16.")
    device = torch.device("cuda")
    key = args.model
    data = Path("data-cache/csat-2022-2026")
    prior = Path("runs/csat-c4-seed42") if key == "c4" else Path("runs/csat-external-lora") / key
    step = read(prior / "selection.json")["selected_step"]
    reference = Path("results/csat-rationale-20261207") / ("report.json" if key == "qwen" else f"{key}.json")
    report = read(reference)
    adapter = prior / "adapters" / f"step-{step}.pt" if key == "c4" else prior / f"adapter-{step}.pt"
    if file_hash(adapter) != report["prior_adapter_sha256"]:
        raise ValueError("Answer-only adapter checksum mismatch")
    saved = torch.load(adapter, map_location="cpu", weights_only=True)
    tokenizer = None
    if key == "c4":
        checkpoint = Path("runs/vlm-series-20261128/extra_sft-c4/cp-5-sft-5965b98d398b/cp-5-sft.pt")
        model, tokenizer = load_model(checkpoint, Path("data-cache/tokenizers-200m/super32/tokenizer.json"), cfg, device)
    val = open_split(data, "val", tokenizer, cfg["dataset"])
    attach_release(val, Path("data-cache/csat_vlm_answer_and_rationale_1950.zip"), "val")
    reference_val = Path("runs/csat-rationale-20261207") / key / "val" / f"step-{report['selected']}.json"
    rationale = verify_first_line(reference_val, val)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if key == "c4":
        restore_adapter(model, saved["adapter"])
        evaluate_paired(model, val, device, cfg["evaluation"], args.output, compute_ce=True)
    else:
        generator = NativeGenerator(key, device, torch.bfloat16, from_cached_revision=True)
        generator.generation_limit = GENERATION_LIMIT
        params = install(generator, key, cfg["model"]["adapter"])
        if key == "varco":
            reduce_varco_vision_memory(generator, open_split(data, "train", None, cfg["dataset"]))
        restore(params, saved)
        evaluate(generator, val, responses(generator, val), args.output)
    control = verify_first_line(args.output, val)
    for condition, summary in (("answer_only", control), ("answer_and_rationale", rationale)):
        print(key, condition, summary["overall"]["correct"], summary["subject_macro_accuracy_pct"])


if __name__ == "__main__":
    main()
