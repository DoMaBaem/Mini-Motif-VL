import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from data.imagenet100 import image_hash
from demo.generate import ContextOverflow, Generator, time_model_generation, timed_generation
from evaluation.generation_profile import profile, reference_image
from evaluation.smolvlm import SmolGenerator
from evaluation.visual import generate, summarize


class Stub:
    device = torch.device("cpu")

    @timed_generation
    def answer(self, image, text, limit):
        return "red", dict(generated_positions=2, input_positions=10, max_new_tokens=limit)


class GenerationCost(unittest.TestCase):
    def test_model_interval_excludes_preprocessing_and_decode(self):
        class Workload:
            device = torch.device("cpu")

            @timed_generation
            def answer(self):
                stats = {"preprocessing_wall_seconds": 3.0}
                with time_model_generation(self.device, stats):
                    pass
                return "red", stats

        # E2E start, model start after preprocessing, model finish, E2E finish after decoding.
        with patch("demo.generate.time.perf_counter", side_effect=[0, 3, 5, 6]):
            _, stats = Workload().answer()
        self.assertEqual((stats["generation_wall_seconds"], stats["model_wall_seconds"]), (6, 2))
        self.assertIsNone(stats["cuda_elapsed_ms"])

    def test_repetition_protocol_and_latency(self):
        answer = Mock(side_effect=Stub().answer)
        result = profile(answer)
        self.assertEqual((answer.call_count, result["warmup"], result["measurements"]), (120, 20, 100))
        self.assertEqual(result["generated_positions"], 200)
        self.assertGreater(result["generated_positions_per_second"], 0)
        self.assertLessEqual(result["wall_latency_ms_median"], result["wall_latency_ms_p95"])

    def test_student_overflow_metadata_survives_scoring(self):
        gen = Generator.__new__(Generator)
        gen.device = torch.device("cpu")
        gen.tokenizer = Mock()
        gen.tokenizer.token_to_id.return_value = 1
        gen.tokenizer.encode.return_value = SimpleNamespace(ids=[1]*500)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = reference_image()
            image.save(root / "in.png")
            row = dict(task="DocVQA", id="id", group="group", question="text", answers=["answer"],
                       image="in.png", image_sha256=image_hash(image))
            result = generate(row, root, gen.answer_with_stats, None)
        stats = result["processor"]
        self.assertEqual(result["failure"], "context_overflow")
        self.assertEqual((stats["input_positions"], stats["visual_positions"], stats["generated_positions"]), (553,49,0))
        self.assertEqual((stats["native_context"], result["max_new_tokens"], stats["original_wh"]), (512,64,[256,192]))
        self.assertEqual(summarize([result])["DocVQA"]["context_overflow_fraction"], 1)
        self.assertGreater(stats["generation_wall_seconds"], 0)
        self.assertGreater(stats["preprocessing_wall_seconds"], 0)
        self.assertIsNone(stats["model_wall_seconds"])
        self.assertIsNone(stats["cuda_elapsed_ms"])

    def test_smol_overflow_carries_native_processor_positions(self):
        gen = SmolGenerator.__new__(SmolGenerator)
        gen.device = torch.device("cpu")
        gen.limit = 12
        gen.config = SimpleNamespace(image_token_id=4)
        gen.processor = Mock(return_value=SimpleNamespace(input_ids=torch.tensor([[1,4,4,2]]),
                                                         pixel_values=torch.empty(1,2,3,32,32)))
        with self.assertRaises(ContextOverflow) as caught:
            gen.answer(reference_image(), "question", 10)
        stats = caught.exception.stats
        self.assertEqual((stats["input_positions"], stats["visual_positions"], stats["frames"]), (4,2,2))
        self.assertEqual((stats["native_context"],stats["max_new_tokens"],stats["processor_image_hw"]), (12,10,[32,32]))
