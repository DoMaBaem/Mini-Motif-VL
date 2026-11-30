import contextlib
import fcntl
import io
import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from data.teacher import read_rows
from scripts.import_teacher_review import import_reviews, main


class BrowserReviewImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / "teacher" / "round-001"
        self.folder.mkdir(parents=True)
        self.download = self.root / "export.jsonl"
        self.output = self.folder / "review-decisions.jsonl"
        self.requests = self.folder / "review-requests.jsonl"
        self.rows = []
        for i,(answer,generated) in enumerate((("2.", "two"), ("2.", "one"), ("yellow", "bright yellow"))):
            row = dict(id=f"test-{i}",prompt="How many?" if i<2 else "Describe the color.",
                       answer=answer,teacher_answer=generated,review="needs_human")
            key = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            self.rows.append(dict(row,review_key=key,decision="",confirmed_mode="",reviewer=""))
        self.write(self.requests, self.rows)

    @staticmethod
    def write(path, rows):
        path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))

    def verdict(self, i, mode="freeform", decision="accepted"):
        return dict(review_key=self.rows[i]["review_key"],reviewer="  사람 검수자 ",confirmed_mode=mode,decision=decision)

    def apply(self):
        return import_reviews(self.download,self.folder,self.output)

    def test_partial_batch_replay_and_complete_merge(self):
        first = self.verdict(0,"count")
        self.write(self.download,[dict(first,reason="참고 의견"),first])
        result=self.apply()
        self.assertEqual((result["added"],result["reviewed"],result["total"]),(1,1,3))
        actual=read_rows(self.output)
        self.assertEqual(actual,[dict(first,reviewer="사람 검수자")])
        prior=self.output.stat()
        self.assertEqual(self.apply()["already_saved"],1)
        self.assertEqual(self.output.stat().st_ino,prior.st_ino)
        self.write(self.download,[first,self.verdict(1,"count","rejected"),self.verdict(2)])
        result=self.apply()
        self.assertEqual((result["added"],result["already_saved"],result["reviewed"]),(2,1,3))
        self.assertEqual([r["decision"] for r in read_rows(self.output)],["accepted","rejected","accepted"])

    def test_conflict_and_invalid_batch_leave_existing_bytes_untouched(self):
        first=self.verdict(0,"count")
        self.write(self.download,[first])
        self.apply()
        prior=self.output.read_bytes()
        new=self.verdict(2)
        for invalid in (dict(first,decision="rejected"), dict(new,reviewer=""), dict(new,reviewer=123),
                        dict(new,review_key="wrong-round"), dict(new,confirmed_mode="guess"),
                        dict(new,decision="maybe"), self.verdict(1,"count","accepted"),
                        {"recommendation":"accept","reason":"AI 의견"},None):
            with self.subTest(invalid=invalid):
                self.write(self.download,[new,invalid])
                with self.assertRaises(ValueError):
                    self.apply()
                self.assertEqual(self.output.read_bytes(),prior)
        self.write(self.download,[new])
        with self.download.open("a") as f:
            f.write("{")
        with self.assertRaises(ValueError):
            self.apply()
        self.assertEqual(self.output.read_bytes(),prior)
        self.write(self.download,[new,dict(new,decision="rejected")])
        with self.assertRaises(ValueError):
            self.apply()
        self.assertEqual(self.output.read_bytes(),prior)

    def test_cli_routes_initial_override_and_explicit_replacement_round(self):
        teacher=self.folder.parent
        initial=teacher/"review-requests.jsonl"
        self.write(initial,self.rows)
        self.write(self.download,[self.verdict(0,"count")])
        override=self.root/"operator"/"decisions.jsonl"
        args=["import_teacher_review.py",str(self.download),"--teacher",str(teacher)]
        with patch.dict(os.environ,{"TEACHER_REVIEWS":str(override)}), contextlib.redirect_stdout(io.StringIO()):
            with patch("sys.argv",args):
                main()
            self.assertTrue(override.is_file())
            self.assertFalse(self.output.exists())
            with patch("sys.argv",[*args,"--folder",str(self.folder)]):
                main()
        self.assertEqual(read_rows(override),read_rows(self.output))
        self.assertFalse((teacher/"review-decisions.jsonl").exists())

    def test_request_binding_and_shared_gui_lock(self):
        self.write(self.download,[self.verdict(0,"count")])
        with self.output.with_name(self.output.name+".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError,"같은 회차"):
                self.apply()
            self.assertFalse(self.output.exists())
        self.rows[0]["teacher_answer"]="edited"
        self.write(self.requests,self.rows)
        with self.assertRaisesRegex(ValueError,"생성 기록"):
            self.apply()
        self.assertFalse(self.output.exists())
