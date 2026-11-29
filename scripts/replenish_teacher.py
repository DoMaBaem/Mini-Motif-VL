"""Fill reviewed CP-5 strata with immutable, same-task replacement rounds."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tokenizers import Tokenizer

from data.language import file_hash
from data.multimodal import QUOTAS
from data.mm_questions import MODES
from data.teacher import eligible, export_review, read_rows, reviewed, write_rows


def fixed_rows(path, rows):
    if not path.exists():
        write_rows(path, rows)
    elif read_rows(path) != rows:
        raise ValueError(f"saved round differs from its source or review history: {path}")


def next_batch(reserve, attempted, needed):
    remaining = needed.copy()
    batch = []
    for row in reserve:
        task = row["task"]
        if remaining[task] > 0 and row["id"] not in attempted:
            batch.append(row)
            remaining[task] -= 1
    if +remaining:
        raise ValueError(f"same-task reserve exhausted; additional source questions required: {dict(+remaining)}")
    return batch


def generate_round(root, source, cache, number):
    subprocess.run(["bash", "scripts/run_logged.sh", f"teacher-replacement-{number:03}",
                    sys.executable, "-m", "data.teacher", "generate", "--root", str(root),
                    "--source", str(source), "--cache", str(cache)], check=True)


def decisions(cache, folder, path):
    requests = folder / "review-requests.jsonl"
    if not requests.exists():
        export_review(cache, requests)
    if not requests.stat().st_size:
        return None
    expected = {r["review_key"] for r in read_rows(requests)}
    last_message = None
    while True:
        message = f"Awaiting human decisions for {requests} in {path}"
        if path.is_file():
            try:
                rows = read_rows(path)
                keys = {r["review_key"] for r in rows}
                if keys - expected or len(keys) != len(rows):
                    raise ValueError("unexpected or repeated review key")
                if keys == expected and all(r.get("decision") in ("accepted", "rejected")
                                            and r.get("confirmed_mode") in MODES
                                            and isinstance(r.get("reviewer"), str)
                                            and r["reviewer"].strip() for r in rows):
                    return path
            except (KeyError, ValueError) as exc:
                message += f" ({exc})"
        if message != last_message:
            print(message, flush=True)
            last_message = message
        time.sleep(30)


def replenish(root, work, first_reviews, tokenizer_path):
    meta = json.loads((root / "dataset.json").read_text())
    if file_hash(tokenizer_path) != meta["tokenizer_sha256"]:
        raise ValueError("student tokenizer differs from the approved dataset")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    first = root / "teacher_candidates.jsonl"
    if file_hash(first) != meta["stages"]["teacher_candidates"]["sha256"]:
        raise ValueError("initial teacher candidates changed")
    reserve_path = root / "teacher-reserve/candidates.jsonl"
    reserve_meta = json.loads((reserve_path.parent / "summary.json").read_text())
    if (file_hash(reserve_path) != reserve_meta["manifest_sha256"]
            or file_hash(root / "dataset.json") != reserve_meta["dataset_sha256"]):
        raise ValueError("reserve or its parent dataset changed")
    # Preserve the fixed reserve order. eligible also checks SFT, holdouts and duplicate questions.
    eligible(root, reserve_path)
    reserve = read_rows(reserve_path)
    initial = read_rows(first)
    all_rows = initial + reserve
    for key in ("id", "image_group", "image_sha256"):
        if len({r[key] for r in all_rows}) != len(all_rows):
            raise ValueError(f"duplicate {key} across initial and reserve questions")
    attempted = set()
    accepted = []
    needed = Counter(QUOTAS["paired"])
    number = 0
    while needed:
        folder = work if number == 0 else work / f"round-{number:03}"
        folder.mkdir(exist_ok=True, parents=True)
        source = first if number == 0 else folder / "candidates.jsonl"
        cache = folder / "responses.sqlite"
        if number:
            batch = next_batch(reserve, attempted, needed)
            fixed_rows(source, batch)
            generate_round(root, source, cache, number)
        else:
            batch = initial
        review_path = first_reviews if number == 0 else folder / "review-decisions.jsonl"
        verdicts = decisions(cache, folder, review_path)
        candidates = reviewed(root, source, cache, verdicts, needed)
        too_long = []
        for row in candidates:
            # Two prefix specials, 49 image positions, two prompt specials and EOS.
            length = 54 + len(tokenizer.encode(row["prompt"]).ids) + len(tokenizer.encode(row["teacher_answer"]).ids)
            if length > 512:
                too_long.append(row["id"])
            else:
                accepted.append(row)
        attempted.update(row["id"] for row in batch)
        needed = Counter(QUOTAS["paired"]) - Counter(row["task"] for row in accepted)
        audit = dict(round=number, source_sha256=file_hash(source), attempts_by_task=dict(Counter(r["task"] for r in batch)),
                     reviews_sha256=file_hash(verdicts) if verdicts else None, over_context=too_long,
                     cumulative_accepted=len(accepted), remaining_by_task=dict(needed))
        fixed_rows(folder / "replacement-audit.jsonl", [audit])
        print(json.dumps(audit, ensure_ascii=False), flush=True)
        number += 1
    fixed_rows(root / "paired.jsonl", accepted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--reviews", type=Path)
    p.add_argument("--tokenizer", type=Path, default=Path("data-cache/tokenizers-200m/super32/tokenizer.json"))
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / "replacement.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replenish(args.root, args.work, args.reviews or args.work / "review-decisions.jsonl", args.tokenizer)
