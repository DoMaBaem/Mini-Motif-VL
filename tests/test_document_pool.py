import hashlib
import json
import importlib.util
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from data import prepare_documents as corpus


class CorpusTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('ahocorasick'), 'requires corpus preparation dependencies')
    def test_frozen_benchmark_index(self):
        # Use a private fixture so the test can run without the cached corpus.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions = root / "questions.jsonl"
            questions.write_text(json.dumps("검증 문항") + "\n")
            (root / "metadata.json").write_text(json.dumps({
                "sha256": corpus.file_hash(questions), "normalized_phrases": 1}))
            index = corpus.benchmark_filter(root)
            self.assertTrue(list(index.iter("첫 번째 검증 문항의 본문")))
            self.assertFalse(list(index.iter("독립 문서")))

    def test_dynamic_split_ratio(self):
        digests = [hashlib.sha256(str(i).encode()).digest() for i in range(500)]
        with patch.object(corpus, "BUDGETS", {"val": (10, 3), "test": (10, 3), "train": (20, 6)}):
            counts = Counter(corpus.split_for_url(key, 0) for key in digests)
            self.assertEqual(len(counts), 3)
            self.assertGreater(counts["train"], counts["val"])
            self.assertGreater(counts["train"], counts["test"])
        # Korean and English production budgets have exactly the same proportions.
        # The hash is deterministic independently of language and caller order.
        self.assertEqual([corpus.split_for_url(key, 0) for key in digests],
                         [corpus.split_for_url(key, 1) for key in digests])
