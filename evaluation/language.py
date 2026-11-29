"""Score the fixed KoBEST and KMMLU evaluation IDs with the completed common CP-1."""
import argparse
import csv
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

import torch

from data.language import file_hash, require_final_cp1
from evaluation.artifacts import finish_external
from models.decoder import Decoder

HARNESS_REVISION = "d6de81643928d653435c431bae19945d41d32520"
# lm_eval/tasks/kobest/{kobest_*.yaml,utils.py} and tasks/kmmlu/default/_default_kmmlu_yaml.
# Preserve whitespace, full-width punctuation, answer order and the default target delimiter.
def prompt_and_choices(task, row):
    if task.startswith("KMMLU/"):
        text = row["question"].strip() + "\n" + "\n".join(f"{c}. {row[c]}" for c in "ABCD") + "\n정답："
        return text, list("ABCD"), int(row["answer"]) - 1
    task = task.removeprefix("KoBEST/")
    gold = int(row["label"])
    if task == "boolq":
        return f"{row['paragraph']} 질문: {row['question']} 답변: ", ["아니오", "예"], gold
    if task == "copa":
        connector = {"원인": " 왜냐하면", "결과": " 그래서"}[row["question"].strip()]
        return f"{row['premise']} {connector}", [row["alternative_1"], row["alternative_2"]], gold
    if task == "wic":
        text = f"문장1: {row['context_1']} 문장2: {row['context_2']} 두 문장에서 {row['word']}가 같은 뜻으로 쓰였나?"
        return text, ["아니오", "예"], gold
    if task == "sentineg":
        return f"문장: {row['sentence']} 긍부정:", ["부정", "긍정"], gold
    if task == "hellaswag":
        return "문장: " + row["context"], [row[f"ending_{i}"] for i in range(1, 5)], gold
    raise ValueError(f"unsupported task {task}")


def encode_pair(tokenizer, context, choice):
    # Preserve the harness delimiter and fix one tokenized context for all SuperBPE choices.
    prefix = context.rstrip()
    continuation = context[len(prefix):] + " " + choice
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False).ids
    answer_ids = tokenizer.encode(continuation, add_special_tokens=False).ids
    return prefix_ids, answer_ids


@torch.inference_mode()
def predict(decoder, tokenizer, prompt, choices, device):
    pairs = [encode_pair(tokenizer, prompt, choice) for choice in choices]
    if any(len(prefix) + len(answer) > 512 for prefix, answer in pairs):
        return {"prediction": -1, "normalized_prediction": -1, "failure": "context_overflow"}
    if any(not prefix or not answer for prefix, answer in pairs) or any(not choice for choice in choices):
        return {"prediction": -1, "normalized_prediction": -1, "failure": "empty_candidate_or_context"}
    scores = []
    for prefix, answer in pairs:
        sequence = torch.tensor([prefix + answer], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _, _ = decoder(decoder.embedding(sequence[:, :-1]))
        conditional = logits[0, len(prefix) - 1:].float().log_softmax(-1)
        ll = conditional.gather(1, sequence[0, len(prefix):, None]).sum().item()
        if not math.isfinite(ll):
            return {"prediction": -1, "normalized_prediction": -1, "failure": "nonfinite_loglikelihood"}
        scores.append(ll)
    return {"prediction": max(range(len(scores)), key=scores.__getitem__),
            "normalized_prediction": max(range(len(scores)), key=lambda i: scores[i] / len(choices[i])),
            "loglikelihood": scores, "failure": None}


def summarize(results):
    by_task = defaultdict(list)
    for row in results:
        by_task[row["task"]].append(row)
    report = {}
    subjects = []
    for task, rows in sorted(by_task.items()):
        n = len(rows)
        failures = sum(r["failure"] is not None for r in rows)
        overflow = sum(r["failure"] == "context_overflow" for r in rows)
        accuracy = sum(r["gold"] == r["prediction"] for r in rows) / n
        metrics = dict(n=n, failures=failures, context_overflow=overflow, overflow_fraction=overflow/n, accuracy=accuracy)
        if task.startswith("KoBEST/"):
            classes = 4 if task == "KoBEST/hellaswag" else 2
            f1 = []
            for label in range(classes):
                true_pos = sum(r["gold"] == r["prediction"] == label for r in rows)
                denom = sum(int(r["gold"] == label) + int(r["prediction"] == label) for r in rows)
                f1.append(2 * true_pos / denom if denom else 0)
            metrics["macro_f1"] = sum(f1) / classes
            if classes == 4:
                metrics["acc_norm"] = sum(r["gold"] == r["normalized_prediction"] for r in rows) / n
        else:
            subjects.append(accuracy)
        report[task] = metrics
    if subjects:
        kmmlu = [v for k, v in report.items() if k.startswith("KMMLU/")]
        report["KMMLU"] = dict(subjects=len(subjects), n=sum(s["n"] for s in kmmlu),
                               macro_accuracy=sum(subjects)/len(subjects), failures=sum(s["failures"] for s in kmmlu),
                               context_overflow=sum(s["context_overflow"] for s in kmmlu))
    return report


def score(args):
    from tokenizers import Tokenizer

    selection = json.loads((args.ids / "selection.json").read_text())
    manifest = args.ids / "questions.jsonl"
    sources = json.loads((args.inputs / "metadata.json").read_text())
    if (file_hash(manifest) != selection["question_ids_sha256"]
            or file_hash(args.inputs / "metadata.json") != selection["input_metadata_sha256"]):
        raise ValueError("evaluation inputs have changed")
    device = torch.device(args.device)
    provenance = dict(ids=selection, harness=HARNESS_REVISION, torch=str(torch.__version__),
                      model=file_hash(args.checkpoint), tokenizer=file_hash(args.tokenizer),
                      implementation=file_hash(Path(__file__)), device=str(device),
                      gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      max_context=512, shots=0, target_delimiter=" ",
                      continuation_tokenization="independent context and continuation, trailing context whitespace on continuation; NFC")
    if finish_external(args.output, "language", manifest, provenance, summarize):
        return
    checkpoint = torch.load(args.checkpoint, mmap=True, weights_only=False, map_location="cpu")
    require_final_cp1(checkpoint)
    if checkpoint["provenance"]["data"]["tokenizer_sha256"] != file_hash(args.tokenizer):
        raise ValueError("CP-1 tokenizer mismatch")
    decoder = Decoder()
    decoder.load_state_dict(checkpoint["model"])
    del checkpoint
    decoder.to(device).eval()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    args.output.mkdir(exist_ok=True, parents=True)
    with sqlite3.connect(args.output / "responses.sqlite") as db:
        db.execute("create table if not exists setup (id integer primary key, value text)")
        db.execute("create table if not exists responses (task text, id text, result text, primary key(task,id))")
        setup = json.dumps(provenance, sort_keys=True)
        db.execute("insert or ignore into setup values (1,?)", (setup,))
        if db.execute("select value from setup where id=1").fetchone()[0] != setup:
            raise ValueError("incompatible previous scoring run")
        db.commit()
        inputs = {}
        results = []
        with manifest.open() as stream:
            for line in stream:
                ref = json.loads(line)
                task = ref["task"]
                if not task.startswith(("KoBEST/", "KMMLU/")):
                    continue
                key = (task, ref["id"])
                prior = db.execute("select result from responses where task=? and id=?", key).fetchone()
                if prior:
                    results.append(json.loads(prior[0]))
                    continue
                if task not in inputs:
                    path = args.inputs / "sources" / ref["source"]
                    evidence = task if task.startswith("KoBEST/") else "KMMLU/data/" + task.split("/")[1] + "-test.csv"
                    if file_hash(path) != sources["inputs"][evidence]["sha256"]:
                        raise ValueError(f"source has changed: {task}")
                    with path.open(encoding="utf-8-sig", newline="") as f:
                        inputs[task] = list(csv.DictReader(f)) if path.name.endswith(".csv-data") else [json.loads(s) for s in f]
                prompt, choices, gold = prompt_and_choices(task, inputs[task][ref["row"]])
                if gold not in range(len(choices)):
                    raise ValueError(f"gold class outside official labels: {key}")
                result = dict(task=task, id=ref["id"], gold=gold, **predict(decoder, tokenizer, prompt, choices, device))
                db.execute("insert into responses values (?,?,?)", (*key, json.dumps(result)))
                db.commit()
                results.append(result)
                if len(results) % 100 == 0:
                    print(f"Language evaluation {len(results)}/6361", flush=True)
    metrics = summarize(results)
    if len(results) != 6361 or metrics["KMMLU"]["subjects"] != 45 or metrics["KMMLU"]["n"] != 1800:
        raise ValueError("incomplete fixed evaluation set")
    if not finish_external(args.output, "language", manifest, provenance, summarize):
        raise ValueError("missing committed language responses")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("inputs", "ids", "checkpoint", "tokenizer", "output"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    score(cli.parse_args())
