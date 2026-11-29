import csv
import json
import tempfile
import unittest
from pathlib import Path

from analysis.language_curves import ensure_export, events, measurements
from data.language import file_hash


def event(kind, step, n, ce):
    return dict(event=kind, step=step, target_tokens=n, ce=ce)


class ValidationIntervals(unittest.TestCase):
    def test_target_weighted_ce_resets_at_val(self):
        rows = [event("train", 1, 1, 10), event("train", 2, 4, 2), event("validation", 2, 4, 3.5),
                event("train", 3, 6, 7), event("validation", 3, 6, 6)]
        raw, intervals = measurements(rows)
        self.assertEqual([r["step_targets"] for r in raw], [1, 3, None, 2, None])
        self.assertEqual([r["token_weighted_train_ce"] for r in intervals], [4, 7])
        self.assertEqual([r["raw_validation_ce"] for r in intervals], [3.5, 6])

    def test_renamed_vlm_checkpoint_survives_interrupted_log_stamp(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent, child = root / "a", root / "b"
            parent.mkdir()
            child.mkdir()
            setup = dict(stage="joint", code={"commit":"test"}, steps=2)
            (parent / "run.json").write_text(json.dumps({**setup,"resume_from":None}))
            cp = parent / "step-000001.pt"
            cp.write_bytes(b"durable")
            (child / "run.json").write_text(json.dumps({**setup, "resume_from":str(cp), "resume_sha256":file_hash(cp)}))
            val = event("validation",1,2,4)
            trained = json.dumps(event("train",1,2,5)) + "\n" + json.dumps(val) + "\n"
            (parent / "metrics.jsonl").write_text(trained + '{"event":"checkp')
            (child / "metrics.jsonl").write_text("")
            self.assertEqual(list(events(child))[-1]["sha256"], file_hash(cp))
            bad = dict(event="checkpoint", step=1, target_tokens=2, path=cp.name, sha256="bad")
            (parent / "metrics.jsonl").write_text(trained + json.dumps(bad) + "\n")
            with self.assertRaisesRegex(ValueError, "stamp"):
                list(events(child))
            cp.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "checksum"):
                list(events(child))

    def test_vlm_resumption_excludes_discarded_updates_and_publishes_raw_and_interval_series(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            parent, child = base / "first", base / "second"
            parent.mkdir()
            child.mkdir()
            settings = {"stage":"sft", "steps":2, "code":{"commit":"first", "source_sha256":{"x":"same"}}}
            (parent / "run.json").write_text(json.dumps(settings))
            checkpoint = parent / "step-000001.pt"
            checkpoint.write_bytes(b"test")
            (child / "run.json").write_text(json.dumps({**settings, "code":{**settings["code"], "commit":"second"},
                                                        "resume_from":str(checkpoint)}))
            pre = [event("train",1,2,5), event("validation",1,2,6), event("train",2,3,9)]
            post = [event("train",2,6,3), event("validation",2,6,4)]
            for path, rows in ((parent, pre), (child, post)):
                (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (child / "summary.json").write_text(json.dumps({"steps":2, "target_tokens":6}))
            self.assertEqual([r["ce"] for r in events(child) if r["event"]=="train"], [5,3])
            out = base / "curves"
            ensure_export(child, out)
            ensure_export(child, out)
            with (out / "interval-ce.csv").open() as stream:
                self.assertEqual([r["token_weighted_train_ce"] for r in csv.DictReader(stream)], ["5.0","3.0"])
            manifest = json.loads((out / "manifest.json").read_text())
            for name, sha in manifest["products"].items():
                self.assertEqual(file_hash(out / name), sha)
