import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from data.language import file_hash
from scripts.run_vlm_series import last_checkpoint, require_verified_data, stage_run
from training.multimodal import compatible_setup, verify_resume


class SeriesTest(unittest.TestCase):
    def test_resume_after_results_commit_binds_training_source_and_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            cp = run / "step-000063.pt"
            cp.write_bytes(b"checkpoint")
            original = dict(code={"commit":"before","source_sha256":{"model.py":"one"}}, train="t", seed=42)
            current = {**original, "code":{"commit":"after","source_sha256":{"model.py":"one"}}}
            (run / "run.json").write_text(json.dumps({**original,"resume_from":None}))
            state = dict(step=63, targets=457, info=original)
            rows = [dict(event="validation", step=63, target_tokens=457),
                    dict(event="checkpoint", step=63, target_tokens=457, path=cp.name, sha256=file_hash(cp))]
            (run / "metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            self.assertEqual(verify_resume(cp, state, current), file_hash(cp))
            self.assertFalse(compatible_setup(original, {**current, "train":"different"}))
            self.assertFalse(compatible_setup(original, {**current, "code":{"source_sha256":{"model.py":"two"}}}))
            cp.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "digest"):
                verify_resume(cp, state, current)

    def test_latest_durable_checkpoint_and_old_data_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run, step in (("original", 32), ("resumed", 64)):
                folder = root / run
                folder.mkdir()
                (folder / f"step-{step:06d}.pt").touch()
            self.assertEqual(last_checkpoint(root, "joint"),root/"resumed/step-000064.pt")
            (root/"resumed/cp-3.pt").touch()
            self.assertEqual(last_checkpoint(root, "joint"),root/"resumed/cp-3.pt")
            (root/"dataset.json").write_text('{"seed":42}')
            with self.assertRaisesRegex(ValueError,"approved dataset"):
                require_verified_data(root)

    def test_completed_alignment_requires_the_original_language_and_vision_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=root/"runs/alignment-b0/cp2-fixture"
            run.mkdir(parents=True)
            results=root/"results"
            results.mkdir()
            tokenizer,vision,language=[root/k for k in ("tokenizer","vision","language")]
            for p in (tokenizer,vision,language):
                p.write_text(p.name)
            for name in ("alignment", "val"):
                (root/f"{name}.jsonl").write_text(name)
            parent={"language":file_hash(language),"vision":file_hash(vision)}
            info=dict(stage="alignment",variant="b0",parent=parent,steps=1250,seed=42,
                      code={"commit":"fixture"},scheduler={"warmup_fraction":0.05},tokenizer=file_hash(tokenizer),
                      train=file_hash(root/"alignment.jsonl"),val=file_hash(root/"val.jsonl"),lr_schedule_sha256="lr hash",
                      ordered_exposures_sha256="order hash", initial_connector_sha256="connector hash")
            (run/"run.json").write_text(json.dumps(info))
            (run/"cp-2.pt").write_bytes(b"fixture")
            (run/"summary.json").write_text(json.dumps(dict(checkpoint="cp-2.pt",steps=1250,
                                                           target_tokens=20001,exposures=20000)))
            val=dict(event="validation",step=1250,target_tokens=20001,ce=3.,by_task={"ko_caption":{}})
            stamp = dict(event="checkpoint",step=1250,target_tokens=20001,path="cp-2.pt",
                         sha256=file_hash(run/"cp-2.pt"))
            (run/"metrics.jsonl").write_text(json.dumps(val)+"\n"+json.dumps(stamp)+"\n")
            args=SimpleNamespace(runs=root/"runs",tokenizer=tokenizer,results=results,data=root)
            with patch("analysis.language_curves.ensure_export"):
                record=stage_run(args,"alignment","b0","--language",language,"--vision",vision)
            self.assertEqual(record["exposures"],20000)
            self.assertEqual(record["final_val_ce"],3.)
            language.write_text("different CP-1")
            with self.assertRaisesRegex(ValueError,"parent"):
                stage_run(args,"alignment","b0","--language",language,"--vision",vision)
