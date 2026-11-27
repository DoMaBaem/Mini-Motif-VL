import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from data.language import file_hash
from scripts.run_vlm_series import stage_run


class SeriesTest(unittest.TestCase):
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
            parent={"language":file_hash(language),"vision":file_hash(vision)}
            info=dict(stage="alignment",variant="b0",parent=parent,steps=1250,seed=42,
                      code={"commit":"fixture"},scheduler={"warmup_fraction":0.05},tokenizer=file_hash(tokenizer),
                      train="train hash",val="val hash",lr_schedule_sha256="lr hash",
                      ordered_exposures_sha256="order hash", initial_connector_sha256="connector hash")
            (run/"run.json").write_text(json.dumps(info))
            (run/"cp-2.pt").write_bytes(b"fixture")
            (run/"summary.json").write_text(json.dumps(dict(checkpoint="cp-2.pt",steps=1250,
                                                           target_tokens=20001,exposures=20000)))
            val=dict(event="validation",step=1250,target_tokens=20001,ce=3.,by_task={"ko_caption":{}})
            (run/"metrics.jsonl").write_text(json.dumps(val)+"\n")
            args=SimpleNamespace(runs=root/"runs",tokenizer=tokenizer,results=results)
            record=stage_run(args,"alignment","b0","--language",language,"--vision",vision)
            self.assertEqual(record["exposures"],20000)
            self.assertEqual(record["final_val_ce"],3.)
            language.write_text("different CP-1")
            with self.assertRaisesRegex(ValueError,"parent"):
                stage_run(args,"alignment","b0","--language",language,"--vision",vision)
