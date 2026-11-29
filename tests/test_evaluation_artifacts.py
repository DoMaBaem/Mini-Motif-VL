import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evaluation.artifacts import atomic_json, finish_external
from evaluation.internal import BatchResults, vision
from evaluation.generation_profile import timing_summary
from evaluation.visual import summarize


class EvaluationArtifacts(unittest.TestCase):
    def test_external_restart_reuses_rows_and_reconstructs_interrupted_summary(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root/"questions.jsonl"
            rows = [{"task":"DocVQA", "id":str(i), "score":0.5, "failure":None} for i in range(2)]
            manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
            prev = {"model":"fixture", "ids":"original"}
            def done(settings=prev):
                return finish_external(root, "visual", manifest, settings, summarize)
            def response(db, row):
                db.execute("insert into results values (?,?,?)", (row["task"], row["id"], json.dumps(row)))
                db.commit()
            with sqlite3.connect(root/"responses.sqlite") as db:
                db.execute("create table metadata(id integer primary key,value text)")
                db.execute("insert into metadata values(1,?)", (json.dumps(prev),))
                db.execute("create table results(task text,id text,value text,primary key(task,id))")
                db.execute("create table generation_profile(id integer primary key,value text)")
                samples = [dict(generation_wall_seconds=.5, generated_positions=1, cuda_elapsed_ms=None)] * 100
                profile = dict(warmup=20, repeats=100, samples=samples, **timing_summary(samples))
                db.execute("insert into generation_profile values(1,?)", (json.dumps(profile),))
                response(db, rows[0])
                self.assertFalse(done())
                response(db, rows[1])
                (root/"summary.json").write_text('{"incomplete"')
                self.assertTrue(done())
                report = json.loads((root/"summary.json").read_text())
                self.assertEqual(report["generation_profile"]["measurements"], 100)
                self.assertEqual(report["evidence"]["row_count"], 2)
                self.assertEqual(report["metrics"]["DocVQA"]["score"], .5)
                self.assertTrue(done())
                with self.assertRaisesRegex(ValueError, "provenance"):
                    done({"model":"other","ids":"original"})
                altered = dict(rows[1], score=.75)
                db.execute("update results set value=? where id='1'", (json.dumps(altered),))
                db.commit()
                with self.assertRaisesRegex(ValueError, "disagrees"):
                    done()
                response(db, dict(rows[0],id="out-of-split"))
                with self.assertRaisesRegex(ValueError, "outside"):
                    done()

    def test_internal_interruption_and_replay(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.sqlite"
            with sqlite3.connect(path) as db:
                cache = BatchResults(db, {"model":"a"})
                first = Mock(return_value={"images":2})
                cache.get("0", first)
                interrupted = Mock(side_effect=RuntimeError("power loss"))
                with self.assertRaisesRegex(RuntimeError, "power loss"):
                    cache.get("1", interrupted)
            with sqlite3.connect(path) as db:
                cache = BatchResults(db, {"model":"a"})
                self.assertEqual(cache.get("0", first), {"images":2})
                first.assert_called_once()
                self.assertEqual(cache.get("1", lambda: {"images":1}), {"images":1})
                self.assertEqual(cache.evidence()["batches"], 2)
                with self.assertRaisesRegex(ValueError, "provenance"):
                    BatchResults(db, {"model":"b"})

    def test_internal_vision_skips_scored_batches_after_interruption(self):
        args = SimpleNamespace(data=Path("unused"))
        setup = {"config":{"model":{}}, "dataset":{"sha256":{"test":"manifest"}},
                 "runtime":{"selected_backend":"MATH"}}
        saved = {"step":18750, "full_steps":18750, "provenance":setup, "model":{}, "post_multiplier":2}
        dataset = SimpleNamespace(provenance=setup["dataset"])
        batches = [(None, range(n)) for n in (2000, 2000, 1000)]
        def metric(n):
            return {"images":n, "ce":2.5, "top1":.25}
        validate = Mock(side_effect=[metric(2000), RuntimeError("interruption"), metric(2000), metric(1000)])
        with TemporaryDirectory() as tmp, patch("evaluation.internal.VisionTest", return_value=dataset), \
                patch("evaluation.internal.VisionClassifier"), patch("evaluation.internal.from_checkpoint"), \
                patch("evaluation.internal.make_loader", return_value=batches), \
                patch("evaluation.internal.validate", validate):
            path = Path(tmp)/"batches.sqlite"
            with sqlite3.connect(path) as db:
                with self.assertRaisesRegex(RuntimeError, "interruption"):
                    vision(args, saved, None, BatchResults(db, setup))
            with sqlite3.connect(path) as db:
                cache = BatchResults(db, setup)
                result = vision(args, saved, None, cache)
                self.assertEqual(cache.evidence()["batches"], 3)
            self.assertEqual(validate.call_count, 4)
            self.assertEqual(result["metrics"], {"ce":2.5, "top1":.25, "images":5000})

    def test_atomic_write_failure_preserves_existing_result(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"score.json"
            atomic_json(path, {"done":True})
            with patch("evaluation.artifacts.json.dump", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    atomic_json(path, {"done":False})
            self.assertEqual(json.loads(path.read_text()), {"done":True})
            self.assertEqual(list(Path(tmp).iterdir()), [path])
