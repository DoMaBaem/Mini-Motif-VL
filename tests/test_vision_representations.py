import math
import unittest

import torch

from analysis.vision_representations import normalized_entropy, ranks, spectra


class SpectrumAndEntropy(unittest.TestCase):
    def test_exact_and_degenerate_spectra(self):
        m = torch.eye(3)
        metrics = ranks(spectra(m)).tolist()
        for actual, expected in zip(metrics, [3, math.log(3), 3, 1]):
            self.assertAlmostEqual(actual, expected)
        self.assertTrue(torch.isnan(ranks(spectra(m * 0))).all())
        self.assertEqual(ranks(spectra(torch.ones(1, 5)))[-1], 0)
        x = torch.randn((2, 5, 3), generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(spectra(x), torch.linalg.svdvals(x.double()))

    def test_normalized_attention(self):
        p = torch.tensor([[.5,.5],[1.,0.]])
        torch.testing.assert_close(normalized_entropy(p), torch.tensor([1.,0.]))
        self.assertEqual(normalized_entropy(torch.ones((1,1))).item(), 0)

    def test_maps_reconstruct_window_and_global_attention(self):
        from analysis.vision_representations import attention_maps
        from models.vision import Rotary2D, VisionAttention, tile_windows, untile_windows
        from training.config import VISION_VARIANTS
        for variant in ("b0", "a1"):
            cfg = VISION_VARIANTS[variant]
            x = torch.randn(2,196,384, generator=torch.Generator().manual_seed(42))
            cos,sin = Rotary2D(cfg.grid,cfg.head_dim,cfg.rope_theta)(x.device)
            for layer in (0, 3):
                model = VisionAttention(cfg,layer,42)
                maps = attention_maps(model, x, cos, sin)
                value = model.to_heads(model.v(x))
                if model.window:
                    value = tile_windows(value, model.grid, model.window)
                if variant == "b0":
                    expected = maps["mha"] @ value
                else:
                    weight = model.lambda_proj(x).sigmoid().transpose(1,2).unsqueeze(-1)
                    if model.window:
                        weight = tile_windows(weight, model.grid, model.window)
                    expected = maps["signal"] @ value - weight * (maps["noise"] @ value)
                if model.window:
                    expected = untile_windows(expected, model.grid, model.window)
                expected = model.out(expected.transpose(1,2).flatten(-2))
                torch.testing.assert_close(expected, model(x,cos,sin), rtol=3e-4, atol=1e-5)


class MappingOutliers(unittest.TestCase):
    def test_pre_post_sites_and_stream_axis(self):
        from collections import Counter
        from contextlib import ExitStack
        from analysis.vision_mapping_outliers import observe_block, outlier_totals
        from analysis.vision_representations import outliers
        from models.vision import Rotary2D, VisionBlock
        from training.config import VISION_VARIANTS
        for variant in ("b0", "r1"):
            cfg = VISION_VARIANTS[variant]
            block = VisionBlock(cfg, 7, 42).eval()
            x = torch.randn(1,196,384, generator=torch.Generator().manual_seed(42))
            if block.uses_streams:
                x = x.unsqueeze(2).expand(-1,-1,4,-1)
            history = {}
            events = Counter()
            def capture(site, tensor):
                events[site] += 1
                history[site] = tensor
            with torch.no_grad(), ExitStack() as stack:
                observe_block(block, capture, stack)
                result = block(x, *Rotary2D(14,64,10000)(x.device))
                stack.close()
                self.assertIs(history["attention_input"], x)
                self.assertIs(history["ffn_post"], result)
                if block.uses_streams:
                    self.assertEqual(history["attention_pre_reduced"].shape, (1,196,384))
                    pre, _, _ = block.ffn_map(history["attention_post_ffn_input"], 2.0)
                    torch.testing.assert_close(history["ffn_pre_reduced"], pre)
                self.assertTrue(all(n == 1 for n in events.values()))
                totals = outlier_totals(result, cfg.norm_eps)
                values = result[:,:,0] if block.uses_streams else result
                torch.testing.assert_close(totals[0], torch.tensor(outliers(values,cfg.norm_eps), dtype=torch.float64))
