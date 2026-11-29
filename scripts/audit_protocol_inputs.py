"""Reproduce the November 29 protocol review on the frozen inputs, without scoring a model."""
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from data.mm_partition import normalized
from evaluation.language import encode_pair, prompt_and_choices


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def multimodal(root, benchmarks):
    banned = set(records(benchmarks / "questions.jsonl"))
    sft = list(records(root / "sft.jsonl"))
    joint = list(records(root / "joint.jsonl"))
    train_groups = {r["image_group"] for r in records(root / "alignment.jsonl")}
    train_groups.update(r["image_group"] for r in joint + sft)
    joint_pairs = {(r["image_group"], normalized(r["prompt"])) for r in joint}
    sft_pairs = {(r["image_group"], normalized(r["prompt"].splitlines()[0]))
                 for r in sft if not r["task"].endswith("caption")}
    summary = {}
    for name in ("joint", "sft", "teacher_candidates", "teacher-reserve/candidates", "val", "test"):
        counts = Counter()
        for r in records(root / (name + ".jsonl")):
            counts["rows"] += 1
            if r["task"].endswith("caption"):
                continue
            prompt = r["prompt"]
            lines = prompt.splitlines()
            counts["blocked_whole_question"] += normalized(prompt) in banned
            counts["blocked_first_line_of_two"] += len(lines) == 2 and normalized(lines[0]) in banned
            if "review_mode" in r:
                counts["tag_" + r["review_mode"]] += 1
                how_many = prompt.casefold().startswith("how many ")
                numeric = re.fullmatch(r"\s*\d+[.!?]?\s*", r["answer"])
                counts["numeric_freeform_subset"] += bool(how_many and numeric and r["review_mode"] == "freeform")
                counts["outside_observed_train_groups"] += r["image_group"] not in train_groups
                counts["same_image_question_first_line_as_sft"] += (r["image_group"], normalized(lines[0])) in sft_pairs
                counts["same_image_whole_question_as_joint"] += (r["image_group"], normalized(prompt)) in joint_pairs
        summary[name] = dict(counts)
    return summary


def language(cache, benchmarks):
    tokenizer = Tokenizer.from_file(str(cache / "tokenizers-200m/super32/tokenizer.json"))
    sources = {}
    totals = Counter()
    changed_by_task = Counter()
    for ref in records(cache / "evaluation-ids/questions.jsonl"):
        task = ref["task"]
        if not task.startswith(("KoBEST/", "KMMLU/")):
            continue
        if task not in sources:
            path = benchmarks / "sources" / ref["source"]
            if path.name.endswith(".csv-data"):
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    sources[task] = list(csv.DictReader(stream))
            else:
                sources[task] = list(records(path))
        prompt, choices, _ = prompt_and_choices(task, sources[task][ref["row"]])
        changed = 0
        over_limit = False
        for choice in choices:
            prefix, suffix = encode_pair(tokenizer, prompt, choice)
            over_limit |= len(prefix) + len(suffix) > 512
            original = prompt + " " + choice
            full_ids = tokenizer.encode(original, add_special_tokens=False).ids
            full_text = tokenizer.decode(full_ids)
            changed += tokenizer.decode(prefix + suffix) != full_text
            if full_text != original:
                key = ("nfc_only_choices" if full_text == unicodedata.normalize("NFC", original)
                       else "other_full_encoding_changes")
                totals[key] += 1
        totals.update(rows=1, choices=len(choices), changed_choices=changed, changed_rows=int(bool(changed)),
                      changed_rows_in_context=int(bool(changed) and not over_limit))
        if changed:
            changed_by_task[task] += 1
    return dict(totals=totals, changed_rows_by_task=changed_by_task)


if __name__ == "__main__":
    cache = Path("data-cache")
    benchmarks = cache / "benchmark-inputs"
    print(json.dumps({"multimodal": multimodal(cache / "multimodal", benchmarks),
                      "language": language(cache, benchmarks)}, indent=2))
