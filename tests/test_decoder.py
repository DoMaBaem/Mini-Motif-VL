import unittest

import torch

from models.decoder import GDLA, DecoderConfig, Experts
from models.vlm import Connector
from training.targets import cap_targets, multimodal_labels, target_loss


class LanguageTests(unittest.TestCase):
    def test_global_and_window_are_causal(self):
        torch.manual_seed(42)
        x = torch.randn(1, 131, 768)
        for layer in (0, 1):
            module = GDLA(layer, 42)
            with torch.no_grad():
                actual = module(x)
                changed = x.clone()
                changed[:, -1] += 3
                torch.testing.assert_close(module(changed)[:, :-1], actual[:, :-1])
                changed = x.clone()
                changed[:, 0] += 3
                out = module(changed)
                if layer == 1:
                    torch.testing.assert_close(out[:, 128:], actual[:, 128:])
                else:
                    self.assertGreater((out[:, -1] - actual[:, -1]).abs().max().item(), 1e-6)

    def test_experts_route_twice_per_token(self):
        moe = Experts(DecoderConfig(), 1, 42)
        x = torch.randn(2, 5, 768, requires_grad=True)
        y, aux, counts = moe(x)
        self.assertEqual(int(counts.sum()), 20)
        self.assertEqual(counts.shape, (8,))
        (y.square().mean() + aux).backward()
        self.assertGreater(moe.router.weight.grad.norm().item(), 0)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_merge_quadrants_and_target_shift(self):
        tokens = torch.arange(196)[:, None].expand(196, 384)[None]
        patches = Connector.patches(tokens)
        self.assertEqual(patches[0, 0, ::384].tolist(), [0, 1, 14, 15])
        labels = torch.tensor([multimodal_labels([1], [3, 4], [5, 6])])
        logits = torch.zeros(1, labels.size(1), 7, requires_grad=True)
        loss, n = target_loss(logits, cap_targets(labels, 1))
        self.assertEqual(n.item(), 1)
        loss.backward()
        self.assertEqual(logits.grad.abs().sum(-1).nonzero().tolist(), [[0, 51]])

    def test_full_alignment_only_updates_connector(self):
        from models.decoder import Decoder
        from models.vision import VisionEncoder
        from models.vlm import Student
        from training.config import VISION_VARIANTS

        torch.manual_seed(42)
        student = Student(VisionEncoder(VISION_VARIANTS["b0"], 42, True), Decoder())
        student.set_stage("alignment")
        prompt, answer = [12, 5], [9, 2]
        before = torch.tensor([[1]])
        previous = student.connector.out.weight.detach().clone()
        logits, _, counts = student(torch.randn(1,3,224,224), before, torch.tensor([prompt + answer]))
        labels = torch.tensor([multimodal_labels([1], prompt, answer)])
        loss, n = target_loss(logits, labels)
        (loss/n).backward()
        self.assertTrue(all(p.grad is None for m in (student.vision, student.language) for p in m.parameters()))
        norm = torch.nn.utils.clip_grad_norm_(student.connector.parameters(), 1.0, error_if_nonfinite=True)
        self.assertGreater(norm.item(), 0)
        self.assertTrue(torch.all(counts.sum(1) == 2*logits.size(1)))
        torch.optim.AdamW(student.connector.parameters(), lr=1e-4).step()
        self.assertFalse(torch.equal(previous, student.connector.out.weight))
