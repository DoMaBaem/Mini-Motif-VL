import json
import tempfile
import unittest
from pathlib import Path

from analysis.vision_milestone import register
from analysis.vision_selection import select, winner


class SelectionTest(unittest.TestCase):
    def test_ce_window_and_both_token_thresholds_precede_accuracy(self):
        def row(name, ce, tokens, acc):
            return dict(variant=name, val_ce=ce, tokens_at_loss=tokens, top1=acc,
                        wall_seconds=1, peak_allocated_bytes=1)
        baseline = row("b0", 2, [10, 20], 0.5)
        for competitor, best in [(row("a1", 2.03, [1, 1], 1), "b0"),
                                 (row("a1", 2.01, [5, 20], 0), "a1"),
                                 (row("a1", 2.01, [None, None], 1), "b0"),
                                 (row("a1", 2.01, [5, 30], 1), "a1")]:
            self.assertEqual(winner([baseline,competitor]), best)

    def test_completed_evidence_and_duplicate_combinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            protocol = folder / "protocol.json"
            protocol.write_text(json.dumps(dict(epochs=10,seed=42,thresholds=[4.5,4.])))
            for i,name in enumerate(("b0","a1","f1","f2","r1","r2","g0")):
                run = folder / (name+"-full-fixture")
                run.mkdir()
                rows = [dict(event="validation",scheduled=True,step=s,images=5000,ce=3.+i,
                             top1=0.7-0.04*i,patch_tokens=s*196,timestamp_utc="2026-11-27T19:00:00+00:00")
                        for s in range(1,21)]
                (run/"metrics.jsonl").write_text("\n".join(json.dumps(v) for v in rows))
                (run/"run.json").write_text(json.dumps(dict(full_steps=20,limit=20,config={"training":{"epochs":10}})))
                result = dict(run=str(run), pilot=False, seed=42, code_commit="fixture",split_hashes={"val":"x"},
                              final_validation=rows[-1],checkpoint=f"{run}/ckpt", checkpoint_sha256=name,
                              session_train_ce_mean=4., train_ce_last_step=3.5, summary=dict(
                              total_training_wall_seconds=100,total_training_wall_hours=100/3600,
                              peak_allocated_bytes=10,parameters=100,images_seen=100))
                (folder/f"{name}.json").write_text(json.dumps(result))
            picked = select(folder,protocol,"finalists")
            self.assertEqual(picked["global_source"],"b0")
            self.assertEqual(picked["alignment_candidates"],["b0","a1"])
            status = folder / "status.md"
            status.write_text("# Experiment status\n\n")
            first = register(folder,"b0",protocol,status)
            self.assertEqual(first["tokens_at_loss"],[196,196])
            register(folder,"b0",protocol,status)
            self.assertEqual(status.read_text().count("본학습 완료"),1)
            (folder/"b0-full-fixture"/"metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows[:15]))
            with self.assertRaises(ValueError):
                select(folder,protocol,"axes")
