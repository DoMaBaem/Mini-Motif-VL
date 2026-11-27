import unittest
from dataclasses import replace

from training.candidates import candidates, resolve, validate_architecture
from training.config import VisionConfig


class CombinationTests(unittest.TestCase):
    def test_selected_axes_and_global(self):
        selected = dict(attention="a1", ffn="f2", residual="r2",global_source="c1")
        options = candidates(**selected)
        for config in options.values():
            self.assertEqual(validate_architecture(config),config)
        self.assertEqual(options["c1"].residual,"addition")
        self.assertEqual(options["c2"].ffn,"swiglu")
        self.assertEqual(options["c3"].attention,"mha")
        self.assertEqual(resolve("gstar",selected),replace(options["c1"],attention_pattern=("global",)*8))
        with self.assertRaises(ValueError):
            resolve("c4",dict(attention="b0",ffn="b0",residual="r2"))
        with self.assertRaises(ValueError):
            validate_architecture(replace(VisionConfig(),dim=768))
