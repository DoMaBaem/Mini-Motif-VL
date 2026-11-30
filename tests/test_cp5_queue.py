"""Exercise approved full-only dispatch and the two-way CP-5 provenance guard."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from data.language import file_hash
from scripts import run_vlm_series as queue
from training import multimodal as trainer


class CP5QueueTest(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.root=Path(stack.enter_context(TemporaryDirectory()))
        self.cp4=self.root/"cp4.pt"
        self.cp4.write_bytes(b"existing CP-4")
        self.parent=file_hash(self.cp4)
        self.write("sft-b0.json",dict(checkpoint=str(self.cp4),checkpoint_sha256=self.parent,final_val_ce=4.2,stage="sft"))
        self.write("joint-b0.json",dict(checkpoint="unused",checkpoint_sha256="joint",final_val_ce=4.6,stage="joint"))
        self.write("alignment-selection.json",dict(variant="b0"))
        self.write("cp5-source-audit.json",dict(format="fixture"))
        self.audit=dict(sha256="source",validation_sha256="val",tokenizer_sha256="tok",
                        question_order_sha256="order",exposures_sha256="rows-and-targets",target_tokens=3000,exposures=2000,steps=125)
        stack.enter_context(patch.object(queue,"require_verified_data"))
        stack.enter_context(patch.object(queue,"verify_source",return_value=self.audit))
        stack.enter_context(patch.object(trainer,"STAGE_CONFIG",self.root/"settings.json"))
        self.cfg=dict(status="proposed",rank=8,alpha=16,dropout=0.0,targets=["q_down","q_up","kv_down","kv_up","out"])
        self.write("settings.json",dict(lora_adapter=self.cfg))
        self.calls=[]
        self.corrupt={}
        def fake_stage(args,stage,variant,*inputs):
            self.calls.append(stage)
            result=dict(checkpoint=stage,checkpoint_sha256=stage,stage=stage,variant=variant,
                        parent={"parent":self.parent},seed=42,tokenizer="tok",train_manifest="source",val_manifest="val",
                        question_order_sha256="order",exposures_sha256="rows-and-targets",target_tokens=3000,
                        exposures=2000,steps=125,scheduler={"epochs":1},lr_schedule_sha256="lr",
                        adaptation="full" if stage=="extra_sft" else "lora",update_routing_bias=stage=="extra_sft",
                        trainable_parameters=10 if stage=="extra_sft" else 2,total_parameters=10,
                        final_val_ce=3.8 if stage=="extra_sft" else 3.9)
            if stage=="lora":
                result["lora"]={k:v for k,v in self.cfg.items() if k!="status"}
                result.update(self.corrupt)
            self.write(f"{stage}-b0.json",result)
            return result
        stack.enter_context(patch.object(queue,"stage_run",fake_stage))
        self.args=SimpleNamespace(data=self.root,results=self.root,tokenizer=self.root/"tokenizer.json",phase="cp5-full")

    def write(self, name, data):
        (self.root/name).write_text(json.dumps(data))

    def test_full_can_run_while_adapter_is_pending_and_no_selection_is_published(self):
        queue.run(self.args)
        self.assertEqual(self.calls,["extra_sft"])
        self.assertFalse((self.root/"cp5-comparison.json").exists())
        self.assertFalse((self.root/"demo-selection.json").exists())
        self.args.phase="cp5"
        with self.assertRaises(ValueError):
            queue.run(self.args)
        self.assertEqual(self.calls,["extra_sft"])

    def test_pair_publishes_only_after_every_matching_control_is_verified(self):
        self.args.phase="cp5"
        self.cfg["status"]="approved"
        self.write("settings.json",dict(lora_adapter=self.cfg))
        for mismatch in ({"exposures_sha256":"wrong"},{"steps":124},{"target_tokens":2999},
                         {"lr_schedule_sha256":"different"},{"trainable_parameters":10}):
            self.corrupt=mismatch
            with self.assertRaises(ValueError):
                queue.run(self.args)
            self.assertFalse((self.root/"cp5-comparison.json").exists())
        self.corrupt={}
        queue.run(self.args)
        report=json.loads((self.root/"cp5-comparison.json").read_text())
        self.assertEqual(report["question_exposures"],{"extra_sft":2000,"lora":2000})
        self.assertEqual(report["trainable_parameters"],{"extra_sft":10,"lora":2})
        self.assertEqual(json.loads((self.root/"demo-selection.json").read_text())["stage"],"extra_sft")
