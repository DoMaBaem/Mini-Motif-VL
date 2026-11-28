"""Verify the prepared manifests and exercise the same inputs used by the VLM trainer."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tokenizers import Tokenizer

from data.language import file_hash
from data.mm_partition import normalized
from data.multimodal import EVAL, QUOTAS, Samples
from data.teacher import eligible


def load(path):
    return json.loads(path.read_text())


def verify(args):
    meta = load(args.data / "dataset.json")
    prompts = load(args.prompts)
    if (meta["caption_prompts"] != prompts or meta["tokenizer_sha256"] != file_hash(args.tokenizer)
            or meta["external_sha256"] != file_hash(args.external / "metadata.json")):
        raise ValueError("dataset and audit inputs differ")
    holdouts = args.external / "holdout-groups.jsonl"
    questions = args.screening / "questions.jsonl"
    if (file_hash(holdouts) != load(args.external / "metadata.json")["holdout_groups_sha256"]
            or file_hash(questions) != load(args.screening / "metadata.json")["sha256"]):
        raise ValueError("benchmark manifests changed")
    with holdouts.open() as stream:
        banned_images = {json.loads(line)["image_sha256"] for line in stream}
    with questions.open() as stream:
        banned_questions = {json.loads(line) for line in stream}

    groups, images = {}, {}
    for name in ("val", "test", "alignment", "joint", "sft", "teacher_candidates"):
        path = args.data / (name + ".jsonl")
        manifest = meta["stages"][name]
        if file_hash(path) != manifest["sha256"]:
            raise ValueError(f"manifest hash mismatch: {name}")
        counts = Counter()
        groups[name], images[name] = set(), set()
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                task = row["task"]
                counts[task] += 1
                image = row["image_sha256"]
                if image in banned_images or not (args.data / row["image"]).is_file():
                    raise ValueError(f"held-out or missing image: {row['id']}")
                if task.endswith("_caption"):
                    if row["prompt"] != prompts[row["language"]]:
                        raise ValueError(f"unexpected caption prompt: {row['id']}")
                elif normalized(row["prompt"]) in banned_questions:
                    raise ValueError(f"benchmark question reused: {row['id']}")
                groups[name].add(row["image_group"])
                images[name].add(image)
        required = EVAL if name in ("val", "test") else QUOTAS.get(name, QUOTAS["paired"])
        if name == "teacher_candidates":
            # The candidate pool may contain reserves for same-task replacements.
            complete = set(counts) == set(required) and all(counts[k] >= n for k, n in required.items())
        else:
            complete = counts == required
        if (not complete or counts != manifest["counts"]
                or counts.total() != len(groups[name]) or counts.total() != len(images[name])):
            raise ValueError(f"invalid counts or repeated image groups: {name}")
    for keys in (groups, images):
        training = set.union(*(keys[k] for k in ("alignment", "joint", "sft", "teacher_candidates")))
        if keys["val"] & keys["test"] or (keys["val"] | keys["test"]) & training:
            raise ValueError("overlapping training or holdout groups")
    eligible(args.data, args.data / "teacher_candidates.jsonl")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    report = {}
    for stage in ("alignment", "joint", "sft"):
        train = Samples(args.data, stage, "train", tokenizer)
        val = Samples(args.data, stage, "val", tokenizer)
        schedule = train.schedule(None)
        if len(schedule) != len(train.rows) or len({i for i, _ in schedule}) != len(train.rows):
            raise ValueError(f"incomplete epoch: {stage}")
        for dataset in (train, val):
            image, _, _, _ = dataset.batch(0, "cpu")
            if tuple(image.shape) != (1, 3, 224, 224):
                raise ValueError(f"unexpected image dimensions: {stage}")
        order = hashlib.sha256()
        for i, n in schedule:
            order.update((json.dumps([train.rows[i]["id"], n], ensure_ascii=False) + "\n").encode())
        report[stage] = dict(samples=len(schedule), updates=(len(schedule)+15)//16,
                             effective_target_tokens=sum(n for _, n in schedule),
                             val_samples=len(val.rows), ordered_exposures_sha256=order.hexdigest())
    return dict(**meta, unique_images=len(set.union(*images.values())),
                dataset_sha256=file_hash(args.data / "dataset.json"),
                benchmark_screening_sha256=file_hash(questions), training_inputs=report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--tokenizer", type=Path, default=Path("data-cache/tokenizers-200m/super32/tokenizer.json"))
    cli.add_argument("--external", type=Path, default=Path("data-cache/visual-benchmarks"))
    cli.add_argument("--screening", type=Path, default=Path("data-cache/benchmark-inputs"))
    cli.add_argument("--prompts", type=Path, default=Path("configs/multimodal/caption-prompts.json"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = verify(args)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    with args.output.open("x") as stream:
        stream.write(text)
    print(json.dumps(result["training_inputs"], indent=2), flush=True)
