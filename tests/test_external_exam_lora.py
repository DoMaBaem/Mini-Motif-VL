"""Regression checks for native-model adapter merging and answer-only loss."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from training.external_exam_lora import AttentionAdapter, response_loss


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
