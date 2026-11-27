import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from data.imagenet100 import VisionSplit
from evaluation.internal import VisionTest, language, vision


class InternalEvaluation(unittest.TestCase):
    def test_training_and_test_loaders_have_distinct_entry_points(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "allowed image splits"):
                VisionSplit(Path(directory), "test", 224)
            with self.assertRaisesRegex(ValueError, "allowed image splits"):
                VisionTest(Path(directory), "train", 224)

    def test_incomplete_checkpoints_fail_before_opening_test(self):
        args = SimpleNamespace(data=Path("unused"))
        with self.assertRaisesRegex(ValueError, "10-epoch"):
            vision(args, {"provenance":{}, "step":100, "full_steps":18750}, None)
        with self.assertRaisesRegex(ValueError, "100M"):
            language(args, {"targets":75_000_000}, None)
