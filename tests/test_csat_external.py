import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from PIL import Image

from evaluation.csat_external import NativeContextOverflow, NativeGenerator, run


class ExternalPredictionsTest(unittest.TestCase):
    def test_prompt_only_and_suffix_decoding(self):
        generator = NativeGenerator.__new__(NativeGenerator)
        generator.generation_limit = 8
        generator.device, generator.dtype = "cpu", "float32"
        generator.processor, generator.model = MagicMock(), MagicMock()
        generator.inference_mode = nullcontext
        generator.context = 12
        processor = generator.processor
        processor.apply_chat_template.return_value = "native template"
        processor.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 4))}
        response = SimpleNamespace(shape=(1, 1))
        output = generator.model.generate.return_value
        output.__getitem__.return_value = response
        processor.batch_decode.return_value = ["4"]
        with Image.new("RGB", (4, 8)) as image:
            answer, stats = generator.answer(image, "read")
            self.assertEqual((answer, stats["input_tokens"], stats["generated_tokens"]), ("4", 4, 1))
            processor.apply_chat_template.assert_called_once_with(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "read"}]}],
                add_generation_prompt=True, tokenize=False,
            )
            processor.assert_called_once_with(text="native template", images=[image], return_tensors="pt")
            generator.model.generate.assert_called_once_with(
                **processor.return_value.to.return_value, do_sample=False, num_beams=1, max_new_tokens=8,
            )
            output.__getitem__.assert_called_once_with((slice(None), slice(4, None)))
            generator.context = 11
            with self.assertRaises(NativeContextOverflow):
                generator.answer(image, "read")

    def test_interrupted_append_error_rows_and_resume_identity(self):
        dataset = SimpleNamespace(
            rows=[{"id": str(i), "prompt": "read"} for i in range(3)],
            verify_assets=lambda: None, load_image=lambda _: Image.new("RGB", (4, 8)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            generator = MagicMock()

            def stop_on_second(image, prompt):
                if generator.answer.call_count == 2:
                    raise KeyboardInterrupt()
                with closing(sqlite3.connect(output / ".run-lock.sqlite3", timeout=0)) as competing:
                    with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                        competing.execute("BEGIN EXCLUSIVE")
                return "4", {}

            generator.answer.side_effect = stop_on_second
            with self.assertRaises(KeyboardInterrupt):
                run(dataset, output, {"commit": "one"}, lambda: generator)
            predictions = output / "predictions.jsonl"
            with predictions.open("ab") as stream:
                stream.write(b'{"interrupted":')
            generator.answer.side_effect = [NativeContextOverflow("long prompt"), RuntimeError("generation failed")]
            run(dataset, output, {"commit": "one"}, lambda: generator)
            rows = [json.loads(line) for line in predictions.read_bytes().splitlines()]
            self.assertEqual([row["id"] for row in rows], ["0", "1", "2"])
            self.assertEqual([row["status"] for row in rows], ["ok", "context_overflow", "inference_error"])
            self.assertEqual([row["prediction"] for row in rows], ["4", None, None])
            run(dataset, output, {"commit": "one"}, lambda: self.fail("completed runs do not load weights"))
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                run(dataset, output, {"commit": "two"}, lambda: self.fail("must refuse mismatched resume"))
