"""Check the project language prompts against a local pinned official harness checkout."""
import argparse
import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import yaml
from datasets import Dataset, disable_progress_bars
from jinja2 import Environment, StrictUndefined

from evaluation.language import HARNESS_REVISION, prompt_and_choices


def check(harness, ids, sources):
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
            total += 1
    if total != 6361:
        raise ValueError(f"unexpected sample count {total}")
    print(f"{total} prompts, choice lists and targets match harness {HARNESS_REVISION}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("harness", "ids", "sources"):
        cli.add_argument("--" + field, type=Path, required=True)
    args = cli.parse_args()
    check(args.harness, args.ids, args.sources)
