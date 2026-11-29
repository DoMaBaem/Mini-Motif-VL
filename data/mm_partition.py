"""Assign global image groups to disjoint internal holdouts before multimodal training."""
import json
import random
import sqlite3
import unicodedata
from collections import defaultdict

from data.language import file_hash
from data.multimodal import EVAL, QUOTAS

TASKS = {"ko_caption":"captions","en_caption":"captions","ko_vqa":"etri",
         "en_vqa":"vqav2","textvqa":"textvqa","docvqa":"docvqa"}


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def connect(self, a, b):
        a, b = sorted((self.find(a), self.find(b)))
        self.parent[b] = a


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def partition(pool, visual, screening, tokenizer, caption_prompts, teacher_candidates, *, frozen=None):
    meta = json.loads((visual/"metadata.json").read_text())
    holdouts = visual/"holdout-groups.jsonl"
    if file_hash(holdouts) != meta["holdout_groups_sha256"]:
        raise ValueError("external holdout manifest changed")
    phrases_path = screening / "questions.jsonl"
    if file_hash(phrases_path) != json.loads((screening/"metadata.json").read_text())["sha256"]:
        raise ValueError("benchmark leakage inputs changed")
    phrases = {json.loads(s) for s in phrases_path.read_text().splitlines()}
    groups = Groups()
    banned = []
    for line in holdouts.read_text().splitlines():
        row = json.loads(line)
        native = row["task"] + ":" + row["group"]
        rgb = "rgb:" + row["image_sha256"]
        groups.connect(native,rgb)
        banned.append(rgb)
    with sqlite3.connect(f"file:{pool.resolve()}?mode=ro", uri=True) as db:
        source_rows = db.execute("select source_key,corpus,revision,group_id,rgb,locator,annotations "
                                 "from examples order by source_key").fetchall()
    sources = defaultdict(list)
    for key, corpus, revision, native, rgb, loc, annotations in source_rows:
        groups.connect(native, "rgb:" + rgb)
        sources[corpus].append((key,revision,native,rgb,json.loads(loc),json.loads(annotations)))
    forbidden = {groups.find(k) for k in banned}
    reserved = set()
    output = {}
    excluded_questions = set()
    def pick(stage, task, count, used_images):
        rows = list(sources[TASKS[task]])
        rng = random.Random(f"42:{stage}:{task}")
        rng.shuffle(rows)
        result = []
        for key,rev,native,rgb,locator,opts in rows:
            gid = groups.find(native)
            if gid in forbidden or gid in reserved or gid in used_images:
                continue
            if task.endswith("_caption"):
                lang = task[:2]
                options = [(j,caption_prompts[lang],a) for j,a in enumerate(opts[lang])]
            else:
                options = [(item.get("id",item.get("annotation_index")),item["prompt"],item["answer"]) for item in opts]
            rng.shuffle(options)
            for j,prompt,answer in options:
                pair = (gid, normalized(prompt))
                if not task.endswith("_caption") and (pair in excluded_questions or normalized(prompt) in phrases):
                    continue
                # CP-2..5 expand one image into 49 connector tokens; four text specials plus EOS.
                if 54 + len(tokenizer.encode(prompt).ids) + len(tokenizer.encode(answer).ids) > 512:
                    continue
                used_images.add(gid)
                row=dict(id=f"{key}:{task}:{j}", source_key=key, source=locator["repo"], revision=rev,
                         task=task, language="ko" if task.startswith("ko_") else "en", image_sha256=rgb,
                         image_group=gid, native_group=native, image="images/"+rgb+".img",
                         prompt=prompt,answer=answer,locator=locator)
                if stage in ("teacher_candidates", "teacher_reserve"):
                    # Exact OCR and count matches can be audited automatically; other responses require review.
                    stripped = answer.strip()
                    numeric = stripped.isdecimal() and any(v in normalized(prompt) for v in ("how many","몇 개","몇 명","몇 마리"))
                    row["review_mode"] = "ocr" if task in ("textvqa","docvqa") else "count" if numeric else "freeform"
                result.append(row)
                break
            if len(result)==count:
                break
        if count is not None and len(result)!=count:
            raise ValueError(f"{stage}/{task}: {len(result)} eligible groups, need {count}; extend the source cache")
        return result
    if frozen is not None:
        for stage, rows in frozen.items():
            for row in rows:
                gid = groups.find("rgb:" + row["image_sha256"])
                if stage in ("teacher_candidates", "val", "test"):
                    reserved.add(gid)
                else:
                    excluded_questions.add((gid, normalized(row["prompt"])))
        used = set()
        return {"teacher_reserve": [r for task in teacher_candidates
                                    for r in pick("teacher_reserve", task, None, used)]}
    for stage, quotas in [("val",EVAL),("test",EVAL),("alignment",QUOTAS["alignment"]),("joint",QUOTAS["joint"]),
                          ("sft",QUOTAS["sft"]),("teacher_candidates",teacher_candidates)]:
        # All strata share distinct image groups within a partition; training stages may reuse groups.
        used_images = set()
        rows = []
        for task, count in quotas.items():
            rows.extend(pick(stage,task,count,used_images))
        if stage in ("val","test"):
            reserved.update(used_images)
        if stage=="sft":
            excluded_questions.update((r["image_group"], normalized(r["prompt"])) for r in rows)
        random.Random(f"42:{stage}:manifest").shuffle(rows)
        output[stage] = rows
    return output
