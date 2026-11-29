import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analysis.language_milestone import Journal, collect
from data.language import BUDGETS, FINAL_CHECKPOINT, file_hash


class LanguageMilestone(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.runs = base / "runs"
        self.results = base / "results"
        self.status = base / "status.md"
        self.status.write_text("# Experiment status\n")
        self.run = self.runs / "cp1-language-test"
        self.run.mkdir(parents=True)
        self.setup = dict(target_tokens=200_000_000, data={"budgets": BUDGETS}, steps=24480,
                          validation_interval=10_000_000, code={"commit":"fixture"}, resume_from=None)
        (self.run / "run.json").write_text(json.dumps(self.setup))
        self.log = self.run / "metrics.jsonl"
        self.journal = Journal()
        self.start = datetime(2026, 11, 28, tzinfo=timezone.utc)
        self.write(0, "checkpoint", path="cp-0-language.pt", sha256="cp0")

    def write(self, i, kind, **extra):
        record = self.record(i, kind, **extra)
        with self.log.open("a") as f:
            f.write(json.dumps(record) + "\n")
        return record

    def record(self, i, kind, **extra):
        return dict(event=kind, step=i*1224, target_tokens=i*10_000_000,
                    timestamp_utc=(self.start + timedelta(hours=i)).isoformat(), **extra)

    def step(self, i):
        self.write(i, "train", train_targets_by_language={"ko": i*7_000_000, "en": i*3_000_000})

    def val(self, i):
        return self.record(i, "validation", task_ce=1.3, auxiliary_loss=.002,
                           by_language={"ko":{"ce":1., "targets":350_000},"en":{"ce":2., "targets":150_000}})

    def through(self, lo, hi):
        for i in range(lo, hi + 1):
            self.step(i)
            with self.log.open("a") as f:
                f.write(json.dumps(self.val(i))+"\n")
            if i == 15:
                cp = self.run / "cp-1-language-150m.pt"
                cp.write_bytes(b"intermediate")
                self.write(i, "checkpoint", path=cp.name, sha256=file_hash(cp))

    def poll(self):
        return collect(self.runs, self.results, self.status, self.journal)

    def test_partial_rotated_final_checkpoint_and_reentry(self):
        self.through(1,17)
        self.step(18)
        line = json.dumps(self.val(18)) + "\n"
        with self.log.open("a") as f:
            f.write(line[:60])
        self.assertEqual(self.poll()["latest_published_validation"], 170_000_000)
        with self.log.open("a") as f:
            f.write(line[60:])
        self.assertEqual(self.poll()["latest_published_validation"], 180_000_000)
        self.log.rename(self.log.with_suffix(".jsonl.1"))
        self.log.touch()
        self.through(19,20)
        self.assertEqual(self.poll()["latest_published_validation"], 190_000_000)
        cp = self.run / FINAL_CHECKPOINT
        cp.write_bytes(b"complete")
        self.write(20, "checkpoint", path=cp.name, sha256=file_hash(cp))
        summary = dict(checkpoint=cp.name, steps=24480, target_tokens=200_000_000,
                       train_targets_by_language={"ko":140_000_000, "en":60_000_000})
        (self.run / "summary.json").write_text(json.dumps(summary))
        self.assertTrue(self.poll()["completed"])
        self.journal = Journal()
        self.assertTrue(self.poll()["completed"])
        self.assertEqual(self.status.read_text().count("<!-- cp1-language-val-"),3)
        with (self.results / "language-validation-200m.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))),20)
        evidence = json.loads((self.results / "language-milestones-180-200m.json").read_text())["milestones"]
        self.assertEqual([r["wall_seconds_since_cp0"] for r in evidence], [18*3600,19*3600,20*3600])
        self.assertEqual(evidence[-1]["last_logged_checkpoint"]["sha256"],file_hash(cp))
        cp.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.poll()

    def test_canonical_resume_omits_discarded_parent_updates_and_records_actual_launch(self):
        self.through(1,18)
        child = self.runs / "cp1-language-resumed"
        child.mkdir()
        cp = self.run / "cp-1-language-150m.pt"
        (child / "run.json").write_text(json.dumps({**self.setup, "resume_from":str(cp)}))
        self.log = child / "metrics.jsonl"
        self.through(16,18)
        launch = self.runs / "resume-console" / "console.log"
        launch.parent.mkdir()
        launch.write_text(f"started\nlog path\ncommand python -m training.language --resume {cp}\n{child}\n")
        s = self.poll()
        self.assertEqual(s["run"], str(child))
        ev = json.loads((self.results / "language-milestones-180-200m.json").read_text())["milestones"][0]
        self.assertEqual(ev["metrics_path"],str(self.log))
        self.assertEqual(ev["train_command"],f"python -m training.language --resume {cp}")
        self.assertEqual(ev["train_targets_by_language"],{"en":54_000_000,"ko":126_000_000})

    def test_real_replay_archives_superseded_observation_and_continues(self):
        self.through(1,18)
        self.poll()
        cp = self.run / "cp-1-language-150m.pt"
        child = self.runs / "cp1-language-replay"
        child.mkdir()
        (child/"run.json").write_text(json.dumps({**self.setup,"resume_from":str(cp)}))
        self.start += timedelta(days=1)
        self.log = child / "metrics.jsonl"
        self.through(16,17)
        self.assertEqual(self.poll()["latest_published_validation"],170_000_000)
        snapshots = list((self.results/"language-validation-history").glob("*.json"))
        self.assertEqual(len(snapshots),1)
        old = json.loads(snapshots[0].read_text())
        self.assertEqual(len(old["superseded"]),3)
        self.assertEqual(len(old["previous_milestones"]["milestones"]),1)
        self.through(18,18)
        self.assertEqual(self.poll()["latest_published_validation"],180_000_000)
        self.assertEqual(self.status.read_text().count("<!-- cp1-language-val-180000000"),2)

    def test_wrong_counts_do_not_publish(self):
        self.through(1,17)
        self.step(18)
        r = self.val(18)
        r["by_language"]["en"]["targets"] = 5
        with self.log.open("a") as f:
            f.write(json.dumps(r)+"\n")
        with self.assertRaisesRegex(ValueError,"counts"):
            self.poll()
        self.assertFalse((self.results / "language-milestones-180-200m.json").exists())
