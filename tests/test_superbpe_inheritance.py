import json
import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.getenv("TEST_SUPERBPE_FORK") == "1", "requires pinned SuperBPE fork with inheritance patch")
class InheritanceTest(unittest.TestCase):
    def test_pair_unseen_in_second_stage_keeps_original_rank(self):
        from tokenizers import Tokenizer, models, trainers

        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            try:
                os.chdir(directory)
                first = models.BPE(vocab={"a":0, "b":1, "c":2, "d":3, "ab":4}, merges=[("a","b")])
                first.save(".")
                second = Tokenizer(models.BPE())
                second.train_from_iterator(["a","b","cd","cd"], trainers.BpeTrainer(vocab_size=6))
                state = json.loads(second.to_str())["model"]
                pairs = [p.split(" ") if isinstance(p,str) else p for p in state["merges"]]
                self.assertEqual(pairs,[["a","b"],["c","d"]])
                self.assertEqual(state["vocab"]["ab"],4)
                self.assertEqual(second.get_vocab_size(),6)
            finally:
                os.chdir(previous)
