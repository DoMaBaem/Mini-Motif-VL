"""Check GDLA adapter scope, exact optimizer recovery and native merged inference."""
import copy
import json
import unittest

import torch
from torch import nn

from models.decoder import GDLA
from models.lora import LoRALinear, attach_lora, checkpoint_weights
from models.vlm import Student
from training.config import TrainingConfig
from training.multimodal import STAGE_CONFIG, approved_lora
from training.vision import optimizer_for


class LoRATest(unittest.TestCase):
    def config(self):
        settings = json.loads(STAGE_CONFIG.read_text())
        settings["lora_adapter"]["status"] = "approved"
        return approved_lora(settings)

    def test_pending_configuration_refuses_launch(self):
        settings = json.loads(STAGE_CONFIG.read_text())
        settings["lora_adapter"]["status"] = "proposed"
        with self.assertRaisesRegex(ValueError, "approval"):
            approved_lora(settings)

    def test_real_gdla_scope_zero_start_and_parameter_count(self):
        language = nn.Module()
        block = nn.Module()
        block.attn = GDLA(0,42)
        language.blocks = nn.ModuleList([block])
        checkpoint = copy.deepcopy(block.attn.state_dict())
        native = GDLA(0,42)
        native.load_state_dict(checkpoint)
        student = Student(nn.Linear(2,2), language)
        x = torch.randn(1,4,768)
        cfg = self.config()
        rng_before = torch.get_rng_state()
        attach_lora(language,cfg,42)
        self.assertTrue(torch.equal(rng_before,torch.get_rng_state()))
        student.set_stage("lora")
        tunable = {n for n,p in student.named_parameters() if p.requires_grad}
        self.assertEqual(tunable,{f"language.blocks.0.attn.{k}.{factor}" for k in cfg.targets
                                  for factor in ("lora_a","lora_b")})
        per_layer = sum(p.numel() for p in student.parameters() if p.requires_grad)
        self.assertEqual(per_layer*12,466944)
        torch.testing.assert_close(block.attn(x),native(x),rtol=0,atol=0)
        opt = optimizer_for(student,TrainingConfig(),trainable_only=True)
        self.assertEqual({id(p) for g in opt.param_groups for p in g["params"]},
                         {id(p) for p in student.parameters() if p.requires_grad})
        block.attn(x).square().mean().backward()
        for k in cfg.targets:
            self.assertGreater(getattr(block.attn,k).lora_b.grad.abs().sum().item(),0)
        self.assertTrue(all(p.grad is None for p in student.parameters() if not p.requires_grad))
        opt.step()
        partial = checkpoint_weights(student,False)
        self.assertIn("language.blocks.0.attn.out.lora_a",partial["model"])
        self.assertNotIn("lora_unmerged",partial)
        student.eval()
        with torch.inference_mode():
            expected = block.attn(x)
        terminal = checkpoint_weights(student,True)
        for name in native.state_dict():
            self.assertIn("language.blocks.0.attn."+name,terminal["model"])
        native.load_state_dict({k.removeprefix("language.blocks.0.attn."):v for k,v in terminal["model"].items()
                                if k.startswith("language.blocks.0.attn.")},strict=True)
        with torch.inference_mode():
            torch.testing.assert_close(expected,native(x),rtol=0,atol=0)
        restored = {**terminal["model"],**terminal["lora_unmerged"]}
        torch.testing.assert_close(restored,partial["model"],rtol=0,atol=0)
        for name, initial in checkpoint.items():
            self.assertTrue(torch.equal(initial,partial["model"]["language.blocks.0.attn."+name]),name)

    def test_interrupt_resume_preserves_optimizer_and_adapter(self):
        cfg = self.config()
        base = nn.Linear(24,48,bias=False)
        def branch():
            layer=LoRALinear(copy.deepcopy(base),cfg,42,"test")
            layer.weight.requires_grad_(False)
            return layer,optimizer_for(layer,TrainingConfig(),trainable_only=True)
        x=torch.randn(3,24)
        def update(layer,opt):
            opt.zero_grad()
            layer(x).square().mean().backward()
            opt.step()
        expected,opt=branch()
        update(expected,opt)
        actual,resumed=branch()
        actual.load_state_dict(copy.deepcopy(expected.state_dict()))
        resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
        update(expected,opt)
        update(actual,resumed)
        torch.testing.assert_close(expected.state_dict(),actual.state_dict(),rtol=0,atol=0)
        torch.testing.assert_close(opt.state_dict(),resumed.state_dict(),rtol=0,atol=0)
