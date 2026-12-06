"""Load the paired CSAT release and score the first generated answer line."""
import json
import re
from zipfile import ZipFile

from data.language import file_hash
from evaluation.csat import normalize

ARCHIVE_SHA = "18373df2e8368504563a0a3199e62ba7e7d385482365538028af789cd09a4b03"
GENERATION_LIMIT = 320


def attach_release(dataset, archive, split):
    if file_hash(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected paired CSAT archive")
    with ZipFile(archive) as bundle:
        rows = [json.loads(line) for line in bundle.read(f"dataset/{split}.jsonl").splitlines()]
        audit = {row["id"]: row for row in map(json.loads, bundle.read("audit/item_status.jsonl").splitlines())}
    if len(rows) != len(dataset.rows):
        raise ValueError("Split length mismatch")
    for original, new in zip(dataset.rows, rows):
        for key in ("id", "split", "subject", "images", "sha256", "image_sizes", "points"):
            if original[key] != new[key]:
                raise ValueError(f"Paired release mismatch at {original['id']} {key}")
        answer = new["final_answer"]
        if (answer != original["answer"] or audit[new["id"]]["accepted_answers"] != original["accepted_answers"]
                or not new["rationale"].strip() or new["answer"] != f"정답: {answer}\n풀이: {new['rationale']}"):
            raise ValueError(f"Paired target mismatch: {new['id']}")
        original["prompt"] = new["prompt"]
        original["training_target"] = new["answer"]


def parse_response(raw, kind):
    first, _, rest = raw.partition("\n")
    match = re.fullmatch(r"\s*정답\s*[:：]\s*(.*?)\s*", first)
    answer = normalize(match[1], kind) if match else None
    rest = rest.strip()
    rationale = re.fullmatch(r"풀이\s*[:：]\s*(.+)", rest, flags=re.DOTALL)
    return answer, rationale[1].strip() if rationale else ""
