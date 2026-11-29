"""Prepare a separate, fixed reserve of unused questions for reviewed CP-5 replacements."""
import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from data.language import file_hash
from data.mm_partition import partition
from data.mm_questions import PROTOCOL, identity_lines
from data.multimodal import QUOTAS
from data.prepare_multimodal import media
from data.teacher import eligible, read_rows


def write_identities(root, stage):
    path = stage / "question-identities.jsonl"
    with path.open("x",encoding="utf8") as out:
        out.writelines(identity_lines(root, stage / "candidates.jsonl"))
    return file_hash(path)


def prepare(args):
    root = args.root
    output = root / "teacher-reserve"
    meta = json.loads((root / "dataset.json").read_text())
    if meta["protocol_version"] != PROTOCOL or file_hash(args.pool) != meta["source_pool_sha256"] or file_hash(args.screening / "questions.jsonl") != meta["screening_sha256"]:
        raise ValueError("dataset protocol or partition inputs changed")
    if file_hash(args.tokenizer) != meta["tokenizer_sha256"] or file_hash(args.external / "metadata.json") != meta["external_sha256"]:
        raise ValueError("reserve inputs differ from the frozen experiment")
    frozen = {}
    for stage in ("val", "test", "alignment", "joint", "sft", "teacher_candidates"):
        path = root / (stage + ".jsonl")
        if file_hash(path) != meta["stages"][stage]["sha256"]:
            raise ValueError(f"frozen manifest changed: {stage}")
        frozen[stage] = read_rows(path)
    candidates = partition(args.pool, args.external, args.screening, Tokenizer.from_file(str(args.tokenizer)),
                           meta["caption_prompts"], QUOTAS["paired"], frozen=frozen)["teacher_reserve"]
    counts = Counter(r["task"] for r in candidates)
    if set(counts) != set(QUOTAS["paired"]):
        raise ValueError(f"no reserves for one or more tasks: {counts}")
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "teacher-reserve"
        stage.mkdir()
        new_images = []
        for row in candidates:
            if row["revision"] not in meta["source_revision"]:
                raise ValueError("reserve question from an unapproved source revision")
            if not (root / row["image"]).is_file():
                new_images.append(row)
                row["image"] = "teacher-reserve/" + row["image"]
        media(stage, {"new": new_images}, args.coco)
        manifest = stage / "candidates.jsonl"
        with manifest.open("x") as stream:
            for row in candidates:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        eligible(root, manifest)
        summary = dict(protocol_version=PROTOCOL, question_identities_sha256=write_identities(root, stage), review_modes=Counter(r["review_mode"] for r in candidates), counts=counts, new_images=len(new_images), seed=42, manifest_sha256=file_hash(manifest),
                       dataset_sha256=file_hash(root / "dataset.json"), source_pool_sha256=file_hash(args.pool),
                       screening_sha256=file_hash(args.screening / "questions.jsonl"))
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data-cache/multimodal"))
    p.add_argument("--pool", type=Path, default=Path("data-cache/mm-source-pool/examples.sqlite"))
    p.add_argument("--external", type=Path, default=Path("data-cache/visual-benchmarks"))
    p.add_argument("--screening", type=Path, default=Path("data-cache/benchmark-inputs"))
    p.add_argument("--tokenizer", type=Path, default=Path("data-cache/tokenizers-200m/super32/tokenizer.json"))
    p.add_argument("--coco", type=Path, default=Path("data-cache/coco2017"))
    prepare(p.parse_args())
