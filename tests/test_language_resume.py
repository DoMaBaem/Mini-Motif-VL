import json
import os
import tempfile
import unittest
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from analysis.language_curves import events
from training import language as lm


class TinyDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 4)
        self.output = torch.nn.Linear(4, 16)
        self.blocks = torch.nn.ModuleList()

    def forward(self, x, routing_stats=False):
        counts = x.new_zeros((11, 8), dtype=torch.long)
        counts[:, :2] = x.shape[1]
        result = self.output(x), x.new_zeros(11), counts
        return (*result, x.new_zeros(11)) if routing_stats else result


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
                     "requires native CUDA BF16")
class ResumeTest(unittest.TestCase):
    def test_seven_checkpoints_and_identical_resumed_training(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            budgets = {"train": (448, 192), "val": (7, 3), "test": (7, 3)}
            saves = (32, 64, 160, 240, 320, 480, 640)
            plan = []
            offsets = {"ko": 0, "en": 0}
            for i in range(640):
                lang = "ko" if i % 10 < 7 else "en"
                start = offsets[lang]
                offsets[lang] += 1
                plan.append((lang, start, start + 1))
            hashes = {}
            for split, counts in budgets.items():
                for lang, count in zip(lm.LANGUAGES, counts):
                    path = root / f"{split}-{lang}.bin"
                    (np.arange(count + 1) % 16).astype("<u2").tofile(path)
                    hashes[path.name] = lm.file_hash(path)
            (root / "dataset.json").write_text(json.dumps(dict(budgets=budgets, files=hashes)))
            routing = root / "routing.json"
            routing.write_text(json.dumps(dict(sequence_aux_weights=[0.] * 11, bias_update=0.)))
            stack.enter_context(patch.multiple(lm, Decoder=TinyDecoder, BUDGETS=budgets, TRAIN_TARGETS=640,
                                CHECKPOINT_TARGETS=saves, VALIDATION_INTERVAL=32, FINAL_CHECKPOINT=lm.checkpoint_name(640)))
            stack.enter_context(patch.object(lm, "training_blocks", return_value=plan))
            stack.enter_context(patch.object(lm, "code_provenance", return_value={"commit": "fixture"}))
            stack.enter_context(patch.dict(os.environ, MINI_MOTIF_LOG_DIR=""))
            def run(folder, resume=None):
                lm.train(Namespace(data=root, routing=routing, runs=root / folder, resume=resume))
                return next((root / folder).iterdir())
            first = run("full")
            for n in saves:
                self.assertTrue((first / lm.checkpoint_name(n)).is_file())
            resumed = run("resumed", first / lm.checkpoint_name(240))
            outputs = [torch.load(path / lm.FINAL_CHECKPOINT, map_location="cpu", weights_only=False)
                       for path in (first, resumed)]
            for key in ("model", "optimizer", "rng", "cuda_rng"):
                torch.testing.assert_close(outputs[0][key], outputs[1][key], rtol=0, atol=0)
            for key in ("targets", "train_targets_by_language", "train_ce_sum", "python_rng"):
                self.assertEqual(outputs[0][key], outputs[1][key])
            history = list(events(resumed))
            self.assertEqual([r["target_tokens"] for r in history if r["event"] == "validation"], list(range(32,641,32)))
            self.assertEqual([r["target_tokens"] for r in history if r["event"] == "checkpoint"], [0, *saves])
            self.assertEqual([r["step"] for r in history if r["event"] == "train"], list(range(1,41)))
