import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.language import file_hash
from data.teacher import REVISION, eligible, finalize, review_status, reviewed


class TeacherReviewTests(unittest.TestCase):
    def test_reference_match_and_freeform_review(self):
        source={"review_mode":"ocr","answer":"A 12"}
        self.assertEqual(review_status(source,"a  12",True),"accepted")
        self.assertEqual(review_status(source,"a  13",True),"rejected")
        self.assertEqual(review_status(source,"a 12",False),"rejected")
        self.assertEqual(review_status({"review_mode":"count","answer":"5."},"five",True),"accepted")
        self.assertEqual(review_status({"review_mode":"count","answer":"5."},"50",True),"rejected")
        source["review_mode"]="freeform"
        self.assertEqual(review_status(source,"A 12",True),"needs_human")

    def test_choice_ids_and_natural_alternatives(self):
        def check(q, reference, answer):
            return review_status(dict(review_mode="choice",prompt=q,answer=reference),answer,True)
        q = "Which color?\n(A) red\n(B) blue\n(C) green\nBe succinct."
        for value in ("B", "2", "blue.", "(B)", "option B"):
            self.assertEqual(check(q, "Blue.", value), "accepted")
        self.assertEqual(check(q, "B", "red"), "rejected")
        self.assertEqual(check("Which? 1) red 2) blue", "2", "blue"), "accepted")
        self.assertEqual(check("Which? A) blue B) blue", "B", "blue"), "rejected")
        self.assertEqual(check("Which? A) 2 B) 5", "2", "B"), "rejected")
        self.assertEqual(check("Is it red or blue?", "blue", "2"), "accepted")
        self.assertEqual(check("Is it red or blue?", "blue", "red"), "rejected")
        self.assertEqual(check("Is it blue or blue?", "B", "2"), "rejected")
        self.assertEqual(check("Can it move?", "No.", "no"), "accepted")
        self.assertEqual(review_status(dict(review_mode="count",answer="두 마리"),"2마리.",True),"accepted")
        self.assertEqual(review_status(dict(review_mode="count",answer="두 마리"),"2명",True),"rejected")

    def test_replacements_and_human_review_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for split in ("joint","sft","val","test"):
                (root/(split+".jsonl")).write_text("")
            rows=[dict(id=str(i),prompt="question "+str(i),answer="answer",image_sha256=str(i),
                       image_group=str(i),revision="source",task="ko_vqa",review_mode="freeform") for i in range(3)]
            (root/"alignment.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
            source=root/"candidates.jsonl"
            source.write_text("".join(json.dumps(row)+"\n" for row in rows))
            cache=root/"cache.db"
            data=eligible(root,source)
            with sqlite3.connect(cache) as db:
                db.execute("CREATE TABLE run (key TEXT PRIMARY KEY,value TEXT NOT NULL)")
                db.execute("INSERT INTO run VALUES ('settings',?)",(json.dumps(dict(source=file_hash(source),revision=REVISION)),))
                db.execute("CREATE TABLE responses (id TEXT PRIMARY KEY,record TEXT NOT NULL)")
                for row in data:
                    value=dict(row,review_key="key"+row["id"],review="needs_human",teacher_answer="result")
                    db.execute("INSERT INTO responses VALUES (?,?)",(row["id"],json.dumps(value)))
            reviews=root/"reviews.jsonl"
            reviews.write_text("".join(json.dumps(dict(review_key="key"+r["id"],decision=d,reviewer="fixture",confirmed_mode="freeform"))+"\n"
                                       for r,d in zip(data,("rejected","accepted","accepted"))))
            with patch.dict("data.teacher.QUOTAS",{"paired":{"ko_vqa":2}}):
                with self.assertRaisesRegex(ValueError,"missing human review"):
                    finalize(root,source,cache,None,root/"paired.jsonl")
                finalize(root,source,cache,reviews,root/"paired.jsonl")
                # A reviewer can identify an objective question missed by the
                # classifier, but cannot waive the reference match.
                decisions=[json.loads(line) for line in reviews.read_text().splitlines()]
                for decision in decisions:
                    decision["confirmed_mode"]="count"
                reviews.write_text("".join(json.dumps(v)+"\n" for v in decisions))
                self.assertEqual(reviewed(root,source,cache,reviews,{"ko_vqa":2}), [])
            chosen=[json.loads(line) for line in (root/"paired.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in chosen],[r["id"] for r in data[1:]])
            (root/"val.jsonl").write_text(json.dumps(rows[0])+"\n")
            with self.assertRaisesRegex(ValueError,"overlaps evaluation"):
                eligible(root,source)
