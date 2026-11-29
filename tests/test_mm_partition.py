import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from data.language import file_hash
from data.mm_partition import Groups, partition
from data.multimodal_pool import canonical_group, schema, store


class PartitionTests(unittest.TestCase):
    def test_transitive_source_and_rgb_aliases(self):
        g = Groups()
        g.connect("coco:12","rgb:x")
        g.connect("DocVQA:9","rgb:y")
        g.connect("coco:12","rgb:y")
        self.assertEqual(g.find("DocVQA:9"),g.find("rgb:x"))
        self.assertEqual(canonical_group("COCO_train2014_000000000012.jpg","x"),"coco:12")
        self.assertEqual(canonical_group(None,"x"),"rgb:x")

    def test_question_body_and_exact_types(self):
        from data.mm_questions import canonical_question, review_mode
        count = "How many flags are shown?\nAnswer briefly."
        self.assertEqual(canonical_question(count), "how many flags are shown?")
        self.assertEqual(review_mode("en_vqa", count, "5."), "count")
        self.assertEqual(review_mode("en_vqa", "Which? 1) red 2) blue", "2"), "choice")
        self.assertEqual(review_mode("en_vqa", "Which team, red or yellow?", "Yellow."), "choice")
        self.assertEqual(review_mode("ko_vqa", "사진에 몇 명이 있나요?", "두 명."), "count")
        self.assertEqual(canonical_question("Two lines\noption B"), "two lines option b")
        self.assertEqual(review_mode("ko_vqa", "그림을 설명해 주세요.", "여러 사람이 있다"), "freeform")

    def test_global_holdout_and_new_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"pool.sqlite"
            with sqlite3.connect(path) as db:
                schema(db)
                for j in range(40):
                    key = str(j)
                    store(db,key,"etri","a"*40,"coco:"+key,"rgb"+key,{"repo":"etri"},
                          [dict(id=key+suffix,prompt="Q"+key+suffix,answer="1") for suffix in ("","a","b","c")])
            holdout = root/"holdout-groups.jsonl"
            holdout.write_text(json.dumps(dict(task="K-MMBench",group="100",image_sha256="rgb0"))+"\n")
            benchmarks = root/"questions.jsonl"
            benchmarks.write_text('"q1"\n')
            (root/"metadata.json").write_text(json.dumps({"holdout_groups_sha256":file_hash(holdout),
                                                          "sha256":file_hash(benchmarks)}))
            tokenizer=SimpleNamespace(encode=lambda s: SimpleNamespace(ids=list(s)))
            with patch("data.mm_partition.EVAL",{"ko_vqa":2}), patch("data.mm_partition.QUOTAS",{
                    "alignment":{}, "joint":{"ko_vqa":4}, "sft":{"ko_vqa":8}}):
                stages=partition(path,root,root,tokenizer,{},{"ko_vqa":5})
            groups=lambda rows:{r["image_group"] for r in rows}
            ev=groups(stages["val"])|groups(stages["test"])
            self.assertEqual(len(ev),4)
            for name in ("joint","sft","teacher_candidates"):
                self.assertFalse(ev & groups(stages[name]))
            all_rows=sum(stages.values(),[])
            self.assertNotIn("Q0",[r["prompt"] for r in all_rows])
            self.assertNotIn("Q1",[r["prompt"] for r in all_rows])
            self.assertFalse({r["id"] for r in stages["sft"]}&{r["id"] for r in stages["teacher_candidates"]})
