import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.language import file_hash
from data.teacher import REVISION, eligible, finalize, review_status


class TeacherReviewTests(unittest.TestCase):
    def test_reference_match_and_freeform_review(self):
        source={"review_mode":"ocr","answer":"A 12"}
        self.assertEqual(review_status(source,"a  12",True),"accepted")
        self.assertEqual(review_status(source,"a  13",True),"rejected")
        self.assertEqual(review_status(source,"a 12",False),"rejected")
        source["review_mode"]="freeform"
        self.assertEqual(review_status(source,"A 12",True),"needs_human")

    def test_replacements_and_human_review_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for split in ("sft","val","test"):
                (root/(split+".jsonl")).write_text("")
            rows=[dict(id=str(i),prompt="question "+str(i),answer="answer",image_sha256=str(i),
                       image_group=str(i),revision="source",task="ko_vqa",review_mode="freeform") for i in range(3)]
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
            reviews.write_text("".join(json.dumps(dict(review_key="key"+r["id"],decision=d,reviewer="fixture"))+"\n"
                                       for r,d in zip(data,("rejected","accepted","accepted"))))
            with patch.dict("data.teacher.QUOTAS",{"paired":{"ko_vqa":2}}):
                with self.assertRaisesRegex(ValueError,"missing human review"):
                    finalize(root,source,cache,None,root/"paired.jsonl")
                finalize(root,source,cache,reviews,root/"paired.jsonl")
            chosen=[json.loads(line) for line in (root/"paired.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in chosen],[r["id"] for r in data[1:]])
            (root/"val.jsonl").write_text(json.dumps(rows[0])+"\n")
            with self.assertRaisesRegex(ValueError,"overlaps evaluation"):
                eligible(root,source)
