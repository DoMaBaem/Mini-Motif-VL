"""Pack NFC language manifests and schedule the approved CP-1 token budget."""
import argparse
import hashlib
import json
import math
import os
import random
import re
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

LANGUAGES = ("ko", "en")
BUDGETS = {"train": (140_000_000, 60_000_000), "val": (350_000, 150_000), "test": (350_000, 150_000)}
TRAIN_TARGETS = sum(BUDGETS["train"])
VALIDATION_INTERVAL = TRAIN_TARGETS // 20
CHECKPOINT_TARGETS = tuple(m * 1_000_000 for m in (10, 20, 50, 75, 100, 150, 200))
def checkpoint_name(targets):
    suffix = f"{targets // 1_000_000}m" if targets % 1_000_000 == 0 else f"{targets}t"
    return f"cp-1-language-{suffix}.pt"


FINAL_CHECKPOINT = checkpoint_name(TRAIN_TARGETS)
SOURCES = {"ko": "HuggingFaceFW/fineweb-2", "en": "HuggingFaceFW/fineweb-edu"}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else stream_hash(stream)


def stream_hash(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def documents(path):
    with path.open(encoding="utf8") as src:
        for line in src:
            row = json.loads(line)
            row["text"] = unicodedata.normalize("NFC", row["text"])
            if row["text"]:
                yield row


def verify_documents(root):
    seen, counts, revisions = {}, {}, {}
    for split in (*BUDGETS, "heldout"):
        for lang in LANGUAGES:
            count = 0
            for row in documents(root / f"{split}-{lang}.jsonl"):
                if row["source"] != SOURCES[lang] or not re.fullmatch("[0-9a-f]{40}", row["revision"]):
                    raise ValueError("expected approved source and immutable revision")
                if revisions.setdefault(lang, row["revision"]) != row["revision"]:
                    raise ValueError("mixed source revisions")
                digest = hashlib.sha256(row["text"].encode()).hexdigest()
                for key in (("id", row["source"], row["id"]), ("text", digest)):
                    if key in seen:
                        raise ValueError(f"repeated document in {split} and {seen[key]}")
                    seen[key] = split
                group = ("group", row["group"])
                if seen.setdefault(group, split) != split:
                    raise ValueError("duplicate group crosses split")
                count += 1
            if not count or (split == "heldout" and count != 1000):
                raise ValueError(f"wrong document count in {split}-{lang}")
            counts[f"{split}-{lang}"] = count
    return counts, revisions


def pack(root, tokenizer_path, output):
    from tokenizers import Tokenizer

    counts, revisions = verify_documents(root)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != 32768:
        raise ValueError("CP-1 requires SuperBPE32K")
    meta = json.loads((tokenizer_path.parent / "recipe.json").read_text())
    if meta.get("transition") != 24576 or meta.get("sha256") != file_hash(tokenizer_path):
        raise ValueError("tokenizer recipe or artifact hash mismatch")
    for lang in LANGUAGES:
        if meta["train_manifest_sha256"][lang] != file_hash(root / f"train-{lang}.jsonl"):
            raise ValueError("tokenizer and LM train manifests differ")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        base = Path(temp) / "packed"
        base.mkdir()
        files = {}
        for split, quotas in BUDGETS.items():
            for lang, n in zip(LANGUAGES, quotas):
                path = base / f"{split}-{lang}.bin"
                remaining = n + 1
                with path.open("wb") as dst:
                    for row in documents(root / f"{split}-{lang}.jsonl"):
                        ids = [tokenizer.token_to_id("<BOS>"), *tokenizer.encode(row["text"]).ids,
                               tokenizer.token_to_id("<EOS>")][:remaining]
                        dst.write(np.asarray(ids, dtype="<u2").tobytes())
                        remaining -= len(ids)
                        if not remaining:
                            break
                if remaining:
                    raise ValueError(f"{split}-{lang} short by {remaining} tokens")
                files[path.name] = file_hash(path)
        info = dict(files=files, tokenizer_sha256=file_hash(tokenizer_path), revisions=revisions,
                    doc_counts=counts, budgets=BUDGETS, manifest_sha256={
                        p.name: file_hash(p) for p in sorted(root.glob("*.jsonl"))
                    })
        (base / "dataset.json").write_text(json.dumps(info, indent=2))
        os.rename(base, output)


def blocks(quotas, seed, batch_multiple=1):
    """Distribute exact target counts across <=511 next-token positions per sequence."""
    parts = [math.ceil(n / 511) for n in quotas]
    parts[0] += (-sum(parts)) % batch_multiple
    rows = []
    for lang, n, count in zip(LANGUAGES, quotas, parts):
        for i in range(count):
            start, end = i * n // count, (i + 1) * n // count
            if not 1 <= end - start <= 511:
                raise ValueError("invalid packed context")
            rows.append((lang, start, end))
    random.Random(seed).shuffle(rows)
    return rows


def training_blocks():
    # Split on the common divisor so both 5%-validation and 75M checkpoint boundaries
    # fall at complete optimizer updates, with the original 70:30 language ratio.
    interval_size = math.gcd(VALIDATION_INTERVAL, *CHECKPOINT_TARGETS)
    intervals = TRAIN_TARGETS // interval_size
    quotas = tuple(n // intervals for n in BUDGETS["train"])
    if sum(quotas) != interval_size or CHECKPOINT_TARGETS[-1] != TRAIN_TARGETS:
        raise ValueError("inconsistent language interval quotas or final checkpoint")
    rows = []
    strides = dict(zip(LANGUAGES, quotas))
    for interval in range(intervals):
        for lang, start, end in blocks(quotas, 42 + interval, 16):
            offset = interval * strides[lang]
            rows.append((lang, offset + start, offset + end))
    return rows


def require_final_cp1(checkpoint):
    provenance = checkpoint.get("provenance", {})
    quotas = provenance.get("data", {}).get("budgets", {}).get("train", ())
    if (checkpoint.get("targets") != TRAIN_TARGETS or tuple(quotas) != BUDGETS["train"]
            or not checkpoint.get("step") or checkpoint["step"] != provenance.get("steps")):
        raise ValueError("requires the completed 200M CP-1 Language (140M Korean / 60M English)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("documents", "tokenizer", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    pack(args.documents, args.tokenizer, args.output)
