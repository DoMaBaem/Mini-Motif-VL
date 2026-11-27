"""Materialize the fixed external evaluation images and register official holdout groups."""
import argparse
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from data.benchmark_questions import REVISIONS
from data.imagenet100 import image_hash
from data.language import file_hash

TEXT_IMAGES = "lmms-lab/textvqa"
TEXT_REVISION = "9c0699cd19768ac5ab97568f6b3cbac4c0062884"
SOURCES = {
    "TextVQA": (TEXT_IMAGES, TEXT_REVISION, "data/validation-", "question_id"),
    "DocVQA": ("lmms-lab/DocVQA", REVISIONS["lmms-lab/DocVQA"], "DocVQA/validation-", "questionId"),
    "K-MMBench": ("NCSOFT/K-MMBench", REVISIONS["NCSOFT/K-MMBench"], "data/dev-", "index"),
}


def prepare(ids, sources, output):
    if output.exists():
        raise FileExistsError(output)
    selection = json.loads((ids / "selection.json").read_text())
    if file_hash(ids / "questions.jsonl") != selection["question_ids_sha256"]:
        raise ValueError("fixed evaluation IDs changed")
    inputs = json.loads((sources / "metadata.json").read_text())
    if file_hash(sources / "metadata.json") != selection["input_metadata_sha256"]:
        raise ValueError("input revisions changed")
    official_file = sources / "sources" / "TextVQA_0.5.1_val.json"
    if file_hash(official_file) != inputs["inputs"]["TextVQA"]["sha256"]:
        raise ValueError("TextVQA annotations changed")
    official = {str(q["question_id"]): q for q in json.loads(official_file.read_text())["data"]}
    selected = defaultdict(dict)
    for line in (ids / "questions.jsonl").read_text().splitlines():
        ref = json.loads(line)
        if ref["task"] in SOURCES:
            selected[ref["task"]][ref["id"]] = ref
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "ready"
        (stage / "images").mkdir(parents=True)
        records = {}
        excluded = set()
        rows_seen = Counter()
        for task, (repo, rev, prefix, key) in SOURCES.items():
            files = sorted(p for p in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
                           if p.startswith(prefix) and p.endswith(".parquet"))
            for file in files:
                cache = hf_hub_download(repo, file, repo_type="dataset", revision=rev)
                table = pq.ParquetFile(cache)
                offset = 0
                for batch in table.iter_batches(batch_size=16):
                    for i, row in enumerate(batch.to_pylist(), offset):
                        qid = str(row[key])
                        ref = selected[task].get(qid)
                        encoded = row["image"]["bytes"]
                        with Image.open(io.BytesIO(encoded)) as image:
                            digest = image_hash(image)
                            dimensions = list(image.size)
                        if task == "TextVQA":
                            annotation = official[qid]
                            if (row["question"] != annotation["question"] or row["image_id"] != annotation["image_id"]
                                    or row["answers"] != annotation["answers"]):
                                raise ValueError(f"TextVQA mirror and official question mismatch: {qid}")
                            group = str(annotation["image_id"])
                        elif task == "DocVQA":
                            group = str(row["docId"])
                        else:
                            group = str(int(qid) % 1000000)
                        excluded.add((task, group, digest))
                        rows_seen[task] += 1
                        if ref is None:
                            continue
                        if (task, qid) in records:
                            raise ValueError(f"duplicate external question: {task}/{qid}")
                        if task != "TextVQA" and (ref["row"] != i or
                                ref["source"] != f"datasets/{repo}@{rev}/{file}"):
                            raise ValueError(f"row locator changed: {task}/{qid}")
                        image_path = Path("images") / (digest + ".img")
                        if not (stage / image_path).exists():
                            (stage / image_path).write_bytes(encoded)
                        data = dict(task=task, id=qid, question=row["question"], image=str(image_path),
                                    image_sha256=digest, group=group, source=repo, revision=rev,
                                    shard=file, row=i, dimensions=dimensions)
                        if task == "K-MMBench":
                            data.update(hint=row["hint"], answer=row["answer"],
                                        options={c: row[c] for c in "ABCDE" if c in row and row[c] is not None})
                        else:
                            data["answers"] = row["answers"]
                        records[(task, qid)] = data
                    offset += len(batch)
                print(f"{task} {file}, holdout rows {rows_seen[task]}", flush=True)
        if rows_seen != {"TextVQA": 5000, "DocVQA": 5349, "K-MMBench": 4329}:
            raise ValueError(f"incomplete official holdout {rows_seen}")
        if set(records) != {(task, qid) for task, refs in selected.items() for qid in refs}:
            raise ValueError("selected question coverage mismatch")
        with (stage / "questions.jsonl").open("w", encoding="utf8") as out:
            for key in sorted(records):
                out.write(json.dumps(records[key], ensure_ascii=False, sort_keys=True) + "\n")
        with (stage / "holdout-groups.jsonl").open("w", encoding="utf8") as out:
            for task, group, digest in sorted(excluded):
                out.write(json.dumps(dict(task=task, group=group, image_sha256=digest), sort_keys=True) + "\n")
        report = dict(revisions={repo: rev for repo, rev, _, _ in SOURCES.values()},
                      ids_sha256=selection["question_ids_sha256"], eligible_rows=dict(rows_seen),
                      scoring_rows={task:len(q) for task,q in selected.items()}, distinct_holdout_group_hash_pairs=len(excluded),
                      stored_images=len(list((stage/"images").iterdir())), questions_sha256=file_hash(stage/"questions.jsonl"),
                      holdout_groups_sha256=file_hash(stage/"holdout-groups.jsonl"))
        (stage/"metadata.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("ids", "sources", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    prepare(args.ids, args.sources, args.output)
