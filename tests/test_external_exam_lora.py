"""Regression checks for native-model adapter merging and answer-only loss."""
import unittest
from types import SimpleNamespace

import torch
from transformers import SiglipVisionConfig, SiglipVisionModel
from torch import nn
from torch.nn import functional as F

from training.external_exam_lora import AttentionAdapter, LastSiglipFeature, response_loss, responses


class MatchedExamTest(unittest.TestCase):
    def test_adapter_initially_neutral_then_merges_and_preserves_bias(self):
        base = nn.Linear(4, 5).requires_grad_(False)
        adapter = AttentionAdapter(base, {"rank": 2, "alpha": 4})
        image = torch.randn(3, 4)
        torch.testing.assert_close(adapter(image), base(image))
        adapter(image).sum().backward()
        self.assertTrue(torch.any(adapter.b.grad != 0))
        self.assertIsNone(base.bias.grad)
        with torch.no_grad():
            adapter.b.fill_(0.125)
            expected = adapter(image)
            torch.testing.assert_close(adapter.eval()(image), expected)
            adapter.train()
            self.assertIsNone(adapter.merged)

    def test_final_siglip_feature_matches_native_before_post_layernorm(self):
        config = SiglipVisionConfig(hidden_size=16, num_attention_heads=2, intermediate_size=32,
                                    num_hidden_layers=3, patch_size=4, image_size=16)
        native = SiglipVisionModel(config).eval()
        # A non-identity output norm distinguishes the pre-norm feature used by VARCO.
        with torch.inference_mode():
            native.vision_model.post_layernorm.bias.fill_(3)
            tiles = torch.randn(2, 3, 16, 16)
            original = native(tiles, output_hidden_states=True)
            compact = LastSiglipFeature(native)(tiles, output_hidden_states=True)
            self.assertTrue(torch.equal(compact.hidden_states[-1], original.hidden_states[-1]))
            self.assertFalse(torch.equal(compact.hidden_states[-1], original.last_hidden_state))

    def test_chat_terminator_is_the_only_supervised_stop(self):
        tok = SimpleNamespace(eos_token_id=151645, encode=lambda text, add_special_tokens: [17])
        cfg = SimpleNamespace(eos_token_id=[151645, 151643])
        gen = SimpleNamespace(processor=SimpleNamespace(tokenizer=tok), model=SimpleNamespace(generation_config=cfg))
        data = SimpleNamespace(rows=[{"answer": "1"}])
        self.assertEqual(responses(gen, data), [[17, 151645]])
        cfg.eos_token_id = [151643]
        with self.assertRaises(ValueError):
            responses(gen, data)

    def test_only_response_and_end_token_are_scored(self):
        inputs = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3)}
        table = torch.randn(8, 8)

        def forward(input_ids, attention_mask, *, use_cache, logits_to_keep):
            self.assertEqual(input_ids.tolist(), [[1, 2, 3, 4]])
            self.assertEqual(attention_mask.shape, input_ids.shape)
            self.assertFalse(use_cache)
            return SimpleNamespace(logits=table[input_ids[:, -logits_to_keep:]])

        loss = response_loss(forward, inputs, [4, 5])
        torch.testing.assert_close(loss, F.cross_entropy(table[[3, 4]],torch.tensor([4, 5]),reduction="sum"))
        self.assertEqual(inputs["input_ids"].tolist(), [[1, 2, 3]])
