"""Freeze existing source image/question/answer records for the two CP-4 adaptation branches."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

from PIL import Image
from tokenizers import Tokenizer

from data.imagenet100 import image_hash
from data.language import file_hash
from data.mm_questions import canonical_question
from data.multimodal import SOURCE_QUOTAS, require_verified_data

MANIFEST = "cp5-source.jsonl"
AUDIT = "cp5-source-audit.json"
FORMAT = "cp5-source-qa-v1"
DONORS = ("teacher_candidates.jsonl", "teacher-reserve/candidates.jsonl")
SOURCE_FIELDS = ("id","image","image_group","image_sha256","native_group","language","task",
                 "source","source_key","revision","locator","prompt","answer")


def rows(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads,stream)


def ordered_exposures(ids, lengths):
    order = list(range(len(ids)))
    random.Random(42).shuffle(order)
    sequence = [ids[i] for i in order]
    exposures = hashlib.sha256()
    for i in order:
        exposures.update((json.dumps([ids[i], lengths[i]], ensure_ascii=False)+"\n").encode())
    return hashlib.sha256(json.dumps(sequence,ensure_ascii=False).encode()).hexdigest(), exposures.hexdigest()


def compile_source(root, tokenizer_path):
    meta = require_verified_data(root)
    tokenizer_hash = file_hash(tokenizer_path)
    if tokenizer_hash != meta["tokenizer_sha256"]:
        raise ValueError("source QA must use the frozen Student tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    for token in ("BOS", "IMAGE", "USER", "ASSISTANT", "EOS"):
        if tokenizer.token_to_id("<"+token+">") is None:
            raise ValueError(f"missing Student special token: {token}")

    observed, used_questions, heldout, heldout_images = set(), set(), set(), set()
    for stage in ("alignment","joint","sft","val","test"):
        for r in rows(root/(stage+".jsonl")):
            group = r["image_group"]
            if stage in ("val", "test"):
                heldout.add(group)
                heldout_images.add(r["image_sha256"])
            else:
                observed.add(group)
                if stage in ("joint","sft"):
                    used_questions.add((group,canonical_question(r["prompt"])))

    selected, lengths, expanded = [], [], []
    ids, groups, images = set(), set(), set()
    counts, origins, skipped = Counter(), {p:Counter() for p in DONORS}, []
    for donor in DONORS:
        for r in rows(root/donor):
            task = r["task"]
            if task not in SOURCE_QUOTAS:
                raise ValueError(f"unexpected source task in frozen cohort: {task}")
            if counts[task] >= SOURCE_QUOTAS[task]:
                continue
            group, rgb = r["image_group"], r["image_sha256"]
            reason = None
            if r["id"] in ids or group in groups or rgb in images:
                reason = "duplicate"
            elif group not in observed or group in heldout or rgb in heldout_images:
                reason = "unseen_or_held_out_image"
            elif (group,canonical_question(r["prompt"])) in used_questions:
                reason = "joint_or_sft_question"
            elif (not r["prompt"].strip() or not r["answer"].strip() or not r["revision"]
                  or r["revision"] not in meta["source_revision"] or not r["source_key"]
                  or r["locator"].get("repo") != r["source"] or r["language"] != ("ko" if task=="ko_vqa" else "en")):
                reason = "incomplete_source_qa"
            else:
                targets = len(tokenizer.encode(r["answer"]).ids)+1  # Response plus EOS.
                positions = 53 + len(tokenizer.encode(r["prompt"]).ids) + targets
                if targets <= 1:
                    reason = "empty_tokenized_source"
                elif positions > 512:
                    reason = "context_overflow"
                else:
                    try:
                        with Image.open(root/r["image"]) as image:
                            if image_hash(image) != rgb:
                                reason = "rgb_mismatch"
                    except OSError:
                        reason = "missing_or_unreadable_image"
            if reason:
                skipped.append(dict(donor=donor,id=r["id"],task=task,reason=reason))
                continue
            selected.append({k:r[k] for k in SOURCE_FIELDS})
            lengths.append(targets)
            expanded.append(positions)
            counts[task] += 1
            origins[donor][task] += 1
            ids.add(r["id"])
            groups.add(group)
            images.add(rgb)
            if counts == SOURCE_QUOTAS:
                break
        if counts == SOURCE_QUOTAS:
            break
    if counts != SOURCE_QUOTAS:
        raise ValueError(f"insufficient eligible source questions: {dict(counts)} / {SOURCE_QUOTAS}")

    payload = "".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in selected).encode()
    question_hash, exposure_hash = ordered_exposures([r["id"] for r in selected],lengths)
    tokens_by_task = Counter()
    for r,n in zip(selected,lengths,strict=True):
        tokens_by_task[r["task"]]+=n
    receipt = dict(format=FORMAT, manifest=MANIFEST, sha256=hashlib.sha256(payload).hexdigest(), seed=42,
                   counts=dict(counts),unique_image_groups=len(groups),exposures=len(selected),
                   steps=(len(selected)+15)//16,epochs=1,target_tokens=sum(lengths),
                   targets_by_task=dict(tokens_by_task),min_positions=min(expanded),max_positions=max(expanded),
                   question_order_sha256=question_hash,exposures_sha256=exposure_hash,tokenizer_sha256=tokenizer_hash,
                   source_field="answer", donor_sha256={p:file_hash(root/p) for p in DONORS},
                   from_donors=origins,excluded=skipped,dataset_sha256=file_hash(root/"dataset.json"),
                   frozen_input_verification_sha256=file_hash(root/"input-verification.json"),
                   benchmark_screening_sha256=meta["screening_sha256"],
                   validation_sha256=file_hash(root/"val.jsonl"),test_sha256=file_hash(root/"test.jsonl"))
    return payload,receipt


def publish_identical(path, payload):
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
            tmp=Path(stream.name)
            try:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
                try:
                    os.link(tmp,path)
                except FileExistsError:
                    pass
            finally:
                tmp.unlink(missing_ok=True)
    if path.read_bytes()!=payload:
        raise ValueError(f"frozen source QA evidence changed: {path}")


def prepare(root, tokenizer_path):
    payload, audit = compile_source(root,tokenizer_path)
    with (root/".cp5-source.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        artifacts = {root/MANIFEST:payload, root/AUDIT:(json.dumps(audit,ensure_ascii=False,indent=2)+"\n").encode()}
        for path,content in artifacts.items():
            if path.exists() and path.read_bytes()!=content:
                raise ValueError(f"frozen source QA evidence changed: {path}")
        for path,content in artifacts.items():
            publish_identical(path,content)
    return audit


def verify_source(root, tokenizer_path):
    payload, expected = compile_source(root,tokenizer_path)
    if ((root/MANIFEST).read_bytes()!=payload
            or json.loads((root/AUDIT).read_text())!=expected):
        raise ValueError("CP-5 source manifest or audit differs from the frozen source examples")
    return expected


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data-cache/multimodal"))
    p.add_argument("--tokenizer",type=Path,default=Path("data-cache/tokenizers-200m/super32/tokenizer.json"))
    p.add_argument("--verify",action="store_true")
    p.add_argument("--summary",type=Path,help="write the same immutable input audit at this additional path")
    args=p.parse_args()
    audit=(verify_source if args.verify else prepare)(args.data,args.tokenizer)
    if args.summary:
        publish_identical(args.summary,(json.dumps(audit,ensure_ascii=False,indent=2)+"\n").encode())
    print(json.dumps(audit,ensure_ascii=False,indent=2))
