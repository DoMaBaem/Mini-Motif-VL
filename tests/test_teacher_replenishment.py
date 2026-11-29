import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from data.imagenet100 import image_hash
from data.language import file_hash
from data.teacher import export_review, generate, read_rows, verify_paired, write_rows
from scripts import replenish_teacher as rounds


class ReplenishmentTest(unittest.TestCase):
    def test_partial_human_decisions_wait_for_remaining_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_rows(folder/"review-requests.jsonl", [{"review_key":"a"},{"review_key":"b"}])
            path = folder/"review-decisions.jsonl"
            write_rows(path, [dict(review_key="a", reviewer="fixture", confirmed_mode="freeform", decision="accepted")])
            def finish_review(_):
                with path.open("a") as stream:
                    stream.write(json.dumps(dict(review_key="b", reviewer="fixture", confirmed_mode="freeform", decision="rejected"))+"\n")
            with patch.object(rounds.time, "sleep", side_effect=finish_review) as wait:
                self.assertEqual(rounds.decisions(None, folder, path), path)
                wait.assert_called_once()

    def test_shortages_reviews_interruption_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "teacher"
            reserve = root / "teacher-reserve"
            work.mkdir()
            reserve.mkdir()
            for name in ("joint","sft", "val", "test"):
                write_rows(root / (name + ".jsonl"), [])
            token_path = root / "tokenizer.json"
            tokenizer = Tokenizer(WordLevel({"unknown": 0}, unk_token="unknown"))
            tokenizer.pre_tokenizer = Whitespace()
            tokenizer.save(str(token_path))

            def row(i, task):
                image = Image.new("RGB", (1, 1), (i, 1, 1))
                image.save(root / f"{i}.png")
                return dict(id=str(i), prompt=f"item{i}", answer="long source" if task=="ko_vqa" else "yes", task=task, revision="fixture",
                            image=f"{i}.png", image_sha256=image_hash(image), image_group=f"group{i}",
                            review_mode="freeform" if task=="ko_vqa" else "ocr")

            write_rows(root/"alignment.jsonl", [dict(image_group=f"group{i}",id=f"caption{i}") for i in range(1,7)])
            first = root / "teacher_candidates.jsonl"
            write_rows(first, [row(1,"ko_vqa"), row(2,"ko_vqa"), row(3,"docvqa")])
            path = reserve / "candidates.jsonl"
            write_rows(path, [row(4,"ko_vqa"), row(5,"docvqa"), row(6,"ko_vqa")])
            meta = {"tokenizer_sha256":file_hash(token_path), "stages":{"teacher_candidates":{"sha256":file_hash(first)}}}
            (root/"dataset.json").write_text(json.dumps(meta))
            (reserve/"summary.json").write_text(json.dumps(dict(manifest_sha256=file_hash(path),
                                                            dataset_sha256=file_hash(root/"dataset.json"))))
            generations = []

            class FakeTeacher:
                def answer(self, image, prompt):
                    key = prompt.splitlines()[0]
                    generations.append(key)
                    answer = {"item3":"wrong", "item4":"x " * 600}.get(key,"yes")
                    return answer, 2, True

            real_decisions = rounds.decisions

            def human_answers(cache, folder, decisions_path):
                requests = folder/"review-requests.jsonl"
                if not requests.exists():
                    export_review(cache, requests)
                if not decisions_path.exists():
                    rows = read_rows(requests)
                    write_rows(decisions_path, [dict(review_key=r["review_key"], reviewer="unit-test",confirmed_mode="freeform",
                                           decision="rejected" if r["id"]=="2" else "accepted") for r in rows])
                return real_decisions(cache, folder, decisions_path)

            def generate_batch(root, source, cache, number):
                if number==2 and "item6" not in generations and not (work/"interrupted").exists():
                    (work/"interrupted").touch()
                    raise RuntimeError("test interruption")
                generate(root, source, cache)

            args = root, work, work/"review-decisions.jsonl", token_path
            with (patch.dict(rounds.QUOTAS, {"paired":{"ko_vqa":2,"docvqa":1}}),
                  patch("data.teacher.Teacher", FakeTeacher),
                  patch("torch.cuda.get_device_name", return_value="fixture"),
                  patch("torch.cuda.max_memory_allocated", return_value=0),
                  patch.object(rounds,"generate_round",side_effect=generate_batch),
                  patch.object(rounds,"decisions",side_effect=human_answers)):
                generate(root, first, work/"responses.sqlite")
                with self.assertRaisesRegex(RuntimeError,"test interruption"):
                    rounds.replenish(*args)
                self.assertFalse((root/"paired.jsonl").exists())
                self.assertEqual({r["id"] for r in read_rows(work/"round-001/candidates.jsonl")},{"4","5"})
                self.assertEqual(read_rows(work/"round-001/replacement-audit.jsonl")[0]["over_context"],["4"])
                rounds.replenish(*args)
                self.assertEqual([r["id"] for r in read_rows(work/"round-002/candidates.jsonl")], ["6"])
                self.assertEqual({r["id"] for r in read_rows(root/"paired.jsonl")},{"1","5","6"})
                self.assertEqual(verify_paired(root)["counts"], {"ko_vqa":2,"docvqa":1})
                digest = file_hash(root/"paired.jsonl")
                rounds.replenish(*args)
                self.assertEqual(file_hash(root/"paired.jsonl"),digest)
                self.assertCountEqual(generations,[f"item{i}" for i in range(1,7)])
                changed = read_rows(root/"paired.jsonl")
                changed[0]["teacher_answer"] = "edited after review"
                (root/"paired.jsonl").write_text("".join(json.dumps(r)+"\n" for r in changed))
                with self.assertRaisesRegex(ValueError, "bound to its review"):
                    verify_paired(root)
            with sqlite3.connect(work/"responses.sqlite") as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM responses").fetchone()[0],3)

    def test_exhausted_task_does_not_borrow_another_quota(self):
        from collections import Counter
        rows=[{"task":"docvqa","id":"x"},{"task":"ko_vqa","id":"y"}]
        with self.assertRaisesRegex(ValueError,"ko_vqa"):
            rounds.next_batch(rows, {"y"}, Counter(ko_vqa=1))
