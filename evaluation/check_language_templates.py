"""Check the project language prompts against a local pinned official harness checkout."""
import argparse
import csv
import importlib.util
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import yaml
from datasets import Dataset, disable_progress_bars
from jinja2 import Environment, StrictUndefined

from tokenizers import Tokenizer

from data.language import file_hash
from evaluation.language import HARNESS_REVISION, encode_pair, prompt_and_choices


def check(harness, ids, sources, tokenizer_path=None):
    tokenizer = Tokenizer.from_file(str(tokenizer_path)) if tokenizer_path else None
    candidates = maximum_length = overflow_rows = changed_rows = changed_choices = 0
    tasks = harness / "lm_eval" / "tasks"
    spec = importlib.util.spec_from_file_location("reference_kobest", tasks / "kobest/utils.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)

    class ReferenceLoader(yaml.SafeLoader):
        pass

    ReferenceLoader.add_constructor("!function", lambda loader, node: getattr(utils, node.value.split(".")[-1]))
    env = Environment(undefined=StrictUndefined)
    by_task = defaultdict(list)
    for line in (ids / "questions.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["task"].startswith(("KoBEST/", "KMMLU/")):
            by_task[row["task"]].append(row)
    disable_progress_bars()
    total = 0
    for task, selected in by_task.items():
        family, name = task.split("/")
        path = sources / selected[0]["source"]
        if family == "KoBEST":
            config = tasks / "kobest" / f"kobest_{name}.yaml"
            data = [json.loads(line) for line in path.read_text().splitlines()]
        else:
            config = tasks / "kmmlu/default/_default_kmmlu_yaml"
            with path.open(encoding="utf-8-sig", newline="") as stream:
                data = list(csv.DictReader(stream))
            for row in data:
                row["answer"] = int(row["answer"])
        reference = yaml.load(config.read_text(), Loader=ReferenceLoader)

        def render(field, doc):
            value = reference[field]
            if callable(value):
                return value(doc)
            if isinstance(value, list):
                return value
            if value in doc:
                return doc[value]
            return env.from_string(value).render(**doc)

        rows = [data[r["row"]] for r in selected]
        processed = reference["process_docs"](Dataset.from_list(rows)) if "process_docs" in reference else rows
        for raw, doc, loc in zip(rows, processed, selected, strict=True):
            text, choices, target = (render(key, doc) for key in ("doc_to_text", "doc_to_choice", "doc_to_target"))
            gold = choices.index(target) if target in choices else int(target)
            if prompt_and_choices(task, raw) != (text, choices, gold):
                raise ValueError(f"prompt, choices or gold label mismatch for {task}/{loc['id']}")
            if tokenizer:
                lengths = []
                changed = False
                for choice in choices:
                    prefix, continuation = encode_pair(tokenizer, text, choice)
                    recovered = tokenizer.decode(prefix + continuation, skip_special_tokens=False)
                    if not prefix or not continuation or recovered != unicodedata.normalize("NFC", text + " " + choice):
                        raise ValueError(f"candidate input changed for {task}/{loc['id']}")
                    whole = tokenizer.encode(text + " " + choice, add_special_tokens=False).ids
                    if prefix + whole[len(prefix):] != prefix + continuation:
                        changed = True
                        changed_choices += 1
                    lengths.append(len(prefix) + len(continuation))
                changed_rows += int(changed)
                candidates += len(choices)
                maximum_length = max(maximum_length, *lengths)
                overflow_rows += int(max(lengths) > 512)
            total += 1
    if total != 6361:
        raise ValueError(f"unexpected sample count {total}")
    print(f"{total} prompts, choice lists and targets match harness {HARNESS_REVISION}")
    if tokenizer:
        report = dict(harness_revision=HARNESS_REVISION, question_manifest_sha256=file_hash(ids / "questions.jsonl"),
                      tokenizer_sha256=file_hash(tokenizer_path), questions=total, candidates=candidates,
                      max_positions=maximum_length, overflow_rows=overflow_rows, nfc_roundtrip_failures=0,
                      rows_changed_from_previous_length_slicing=changed_rows,
                      choices_changed_from_previous_length_slicing=changed_choices)
        print(json.dumps(report))
        return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("harness", "ids", "sources"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--tokenizer", type=Path, help="also verify every tokenized continuation against the NFC input")
    cli.add_argument("--output", type=Path, help="save the frozen-tokenizer round-trip audit report")
    args = cli.parse_args()
    if args.output and not args.tokenizer:
        cli.error("--output requires --tokenizer")
    report = check(args.harness, args.ids, args.sources, args.tokenizer)
    if args.output:
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
