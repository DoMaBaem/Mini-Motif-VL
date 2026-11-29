"""Assign global image groups to disjoint internal holdouts before multimodal training."""
import json
import random
import sqlite3
from collections import defaultdict

from data.language import file_hash
from data.mm_questions import canonical_question, normalized, review_mode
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
    observed = set()
    caption_groups = set()

    def pick(stage, task, count, used_images, *, reference=False):
        rows = list(sources[TASKS[task]])
        rng = random.Random(f"42:{stage}:{task}")
        rng.shuffle(rows)
        result = []
        for key,rev,native,rgb,locator,opts in rows:
            gid = groups.find(native)
            if gid in forbidden or gid in reserved or gid in used_images:
                continue
            teacher = stage in ("teacher_candidates", "teacher_reserve")
            if teacher and gid not in observed:
                continue
            if stage in ("val", "test") and not reference and gid in caption_groups:
                continue
            if task.endswith("_caption"):
                lang = task[:2]
                options = [(j,caption_prompts[lang],a) for j,a in enumerate(opts[lang])]
            else:
                options = [(item.get("id",item.get("annotation_index")),item["prompt"],item["answer"]) for item in opts]
            rng.shuffle(options)
            for j,prompt,answer in options:
                question = normalized(prompt) if reference else canonical_question(prompt)
                if not task.endswith("_caption") and (question in phrases or (teacher and (gid, question) in excluded_questions)):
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
                    row["review_mode"] = review_mode(task, prompt, answer)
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
                    observed.add(gid)
                    if stage in ("joint", "sft"):
                        excluded_questions.add((gid, canonical_question(row["prompt"])))
        used = set()
        return {"teacher_reserve": [r for task in teacher_candidates
                                    for r in pick("teacher_reserve", task, None, used)]}
    # Reconstruct the original fixed caption cohorts before correcting non-caption
    # holdouts. These IDs, their captions and ordering are already published.
    captions = {}
    for stage, quotas in (("val", EVAL), ("test", EVAL), ("alignment", QUOTAS["alignment"])):
        used = set()
        captions[stage] = []
        for task, count in quotas.items():
            rows = pick(stage, task, count, used, reference=True)
            if task.endswith("_caption"):
                captions[stage].extend(rows)
        if stage in ("val", "test"):
            reserved.update(used)
    caption_groups.update(r["image_group"] for rows in captions.values() for r in rows)
    reserved.clear()

    for stage, quotas in (("val", EVAL), ("test", EVAL), ("alignment", QUOTAS["alignment"]),
                          ("joint", QUOTAS["joint"]), ("sft", QUOTAS["sft"]), ("teacher_candidates", teacher_candidates)):
        rows = list(captions.get(stage, ()))
        used_images = {r["image_group"] for r in rows}
        for task, count in quotas.items():
            if stage in captions and task.endswith("_caption"):
                continue
            rows.extend(pick(stage, task, count, used_images))
        if stage in ("val", "test"):
            reserved.update(used_images)
        elif stage != "teacher_candidates":
            observed.update(used_images)
            if stage in ("joint", "sft"):
                excluded_questions.update((r["image_group"], canonical_question(r["prompt"])) for r in rows)
        random.Random(f"42:{stage}:manifest").shuffle(rows)
        output[stage] = rows
    return output
