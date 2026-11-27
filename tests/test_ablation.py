import unittest

import torch

from models.vision import StreamMapping, Rotary2D, VisionAttention, VisionClassifier
from training.config import VISION_VARIANTS


class VisionAblationTests(unittest.TestCase):
    def test_differential_pair_shares_keys_values(self):
        cfg = VISION_VARIANTS["a1"]
        x = torch.randn(1, 196, 384)
        angles = Rotary2D(14, 64, cfg.rope_theta)(x.device)
        for layer in (0, 3):
            baseline = VisionAttention(VISION_VARIANTS["b0"], layer, 42)
            diff = VisionAttention(cfg, layer, 42)
            with torch.no_grad():
                diff.noise_q.weight.copy_(diff.q.weight)
            result = diff(x, *angles)
            torch.testing.assert_close(result, baseline(x, *angles) * 0.5)
            result.square().mean().backward()
            for projection in (diff.noise_q, diff.lambda_proj):
                self.assertGreater(projection.weight.grad.abs().sum().item(), 0)

    def test_stream_mapping_reference(self):
        cfg = VISION_VARIANTS["r1"]
        mapping = StreamMapping(cfg, 42, "vision.0.mhc_attn")
        x = torch.randn(2, 3, 4, 384)
        reduced, post, mixed = mapping(x, 2.0)
        raw = mapping.project(mapping.norm(x.flatten(-2)))
        residual = raw[..., 8:].reshape(2, 3, 4, 4) * mapping.alpha[2] + mapping.res_bias
        matrix = residual.double().exp()
        for _ in range(20):
            matrix = matrix / matrix.sum(-1, keepdim=True)
            matrix = matrix / matrix.sum(-2, keepdim=True)
        torch.testing.assert_close(mixed, (matrix @ x.double()).float())
        torch.testing.assert_close(matrix.sum(-1), torch.ones_like(matrix[..., 0]))
        expected_pre = (raw[..., :4] * mapping.alpha[0] + mapping.pre_bias).sigmoid()
        torch.testing.assert_close(reduced, (expected_pre.unsqueeze(-1) * x).sum(-2))
        alternate = StreamMapping(VISION_VARIANTS["r2"], 42, "vision.0.mhc_attn")
        torch.testing.assert_close(alternate(x, 1.0)[1], post / 2)

    def test_variants_classifier_backward(self):
        for variant in ("a1", "f1", "g0", "f2", "r1", "r2"):
            with self.subTest(variant=variant):
                model = VisionClassifier(VISION_VARIANTS[variant], 42, True)
                logits = model(torch.zeros(1, 3, 224, 224).normal_())
                self.assertEqual(tuple(logits.shape), (1, 100))
                logits.float().square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))
