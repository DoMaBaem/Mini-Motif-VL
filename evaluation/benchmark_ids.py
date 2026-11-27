"""Freeze Seed-42 evaluation question IDs and source row locators before model scoring."""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from data.benchmark_questions import REVISIONS
from data.language import file_hash


def select(rows, count):
    ordered = sorted(rows, key=lambda r: r["id"])
    if len({r["id"] for r in ordered}) != len(rows):
        raise ValueError("duplicate evaluation ID")
    if count is None:
        return ordered
    selected = random.Random(42).sample(ordered, count)
    return sorted(selected, key=lambda r: r["id"])


def collect(inputs, output):
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((inputs / "metadata.json").read_text())
    cache = inputs / "sources"
    if meta["revisions"] != REVISIONS:
        raise ValueError("input revisions do not match")

    def checked(path, evidence):
        if file_hash(path) != meta["inputs"][evidence]["sha256"]:
            raise ValueError(f"source hash mismatch: {path}")
        return path

    groups = {}
    for task in ("boolq", "copa", "hellaswag", "sentineg", "wic"):
        key = f"KoBEST/{task}"
        name = "skt_kobest_v1-test.jsonl-" + task
        with checked(cache / name, key).open() as source:
            rows = [dict(id=f"{task}/{i}", source=name, row=i) for i, _ in enumerate(source)]
        if len(rows) != meta["inputs"][key]["rows"]:
            raise ValueError(key)
        groups[key] = select(rows, None)
    for path in sorted(cache.glob("HAERAE-HUB_KMMLU-*-test.csv-data")):
        subject = path.name.removeprefix("HAERAE-HUB_KMMLU-").removesuffix("-test.csv-data")
        evidence = f"KMMLU/data/{subject}-test.csv"
        with checked(path, evidence).open(encoding="utf-8-sig", newline="") as source:
            rows = [dict(id=f"{subject}/{i}", source=path.name, row=i) for i, _ in enumerate(csv.DictReader(source))]
        if len(rows) != meta["inputs"][evidence]["rows"]:
            raise ValueError(subject)
        groups["KMMLU/" + subject] = select(rows, 40)
    name = "TextVQA_0.5.1_val.json"
    questions = json.loads(checked(cache / name, "TextVQA").read_text())["data"]
    groups["TextVQA"] = select([dict(id=str(q["question_id"]), source=name, row=i)
                                for i, q in enumerate(questions)], 1000)
    fs = HfFileSystem()
    for task, repo, field, count in [("DocVQA", "lmms-lab/DocVQA", "questionId", 1000),
                                     ("K-MMBench", "NCSOFT/K-MMBench", "index", None)]:
        prefix = f"datasets/{repo}@{REVISIONS[repo]}/"
        sources = sorted(p for p in meta["inputs"] if p.startswith(prefix))
        rows = []
        for source in sources:
            with fs.open(source, "rb", block_size=1024**2) as src:
                ids = pq.read_table(src, columns=[field]).column(0).to_pylist()
            if len(ids) != meta["inputs"][source]["rows"] or any(i is None for i in ids):
                raise ValueError(f"source IDs missing: {source}")
            rows.extend(dict(id=str(qid), source=source, row=i) for i, qid in enumerate(ids))
        groups[task] = select(rows, count)
    counts = Counter()
    for task, rows in groups.items():
        counts[task.split("/")[0]] += len(rows)
    if counts != {"KoBEST": 4561, "KMMLU": 1800, "TextVQA": 1000, "DocVQA": 1000, "K-MMBench": 4329}:
        raise ValueError(f"incomplete benchmark scope: {counts}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        ready = Path(temp) / "ready"
        ready.mkdir()
        with (ready / "questions.jsonl").open("w", encoding="utf8") as out:
            for task, rows in groups.items():
                for row in rows:
                    out.write(json.dumps({"task": task, **row}, sort_keys=True) + "\n")
        report = dict(seed=42, counts=counts, revisions=REVISIONS,
                      input_metadata_sha256=file_hash(inputs / "metadata.json"),
                      question_ids_sha256=file_hash(ready / "questions.jsonl"),
                      selection="Sort ID strings; Python Random(42).sample within each sampled stratum. "
                                "KoBEST and K-MMBench use all rows. Source rows are zero indexed.")
        (ready / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
        ready.rename(output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    collect(args.inputs, args.output)
