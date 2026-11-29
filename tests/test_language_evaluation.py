import types
import unittest

import torch

from evaluation.language import encode_pair, predict, prompt_and_choices, summarize


class Letters:
    def encode(self, s, add_special_tokens=False):
        return types.SimpleNamespace(ids=[ord(c) % 127 for c in s])


class ConstantModel:
    def embedding(self, x):
        return x

    def __call__(self, x):
        return torch.zeros((*x.shape, 127)), None, None


class LanguageEvaluation(unittest.TestCase):
    def test_range_and_full_denominator(self):
        rows = [dict(task="KoBEST/boolq", gold=g, prediction=p, failure=e)
                for g,p,e in [(0,0,None),(1,-1,"context_overflow"),(1,1,None)]]
        row = summarize(rows)["KoBEST/boolq"]
        self.assertEqual(row["n"], 3)
        self.assertAlmostEqual(row["macro_f1"], (1 + 2/3) / 2)
        self.assertAlmostEqual(row["accuracy"], 2/3)
        self.assertEqual(row["context_overflow"], 1)

    def test_harness_whitespace_and_fullwidth_punctuation(self):
        src = dict(question=" 원인 ", premise="P", alternative_1="A", alternative_2="B", label=1)
        self.assertEqual(prompt_and_choices("KoBEST/copa", src), ("P  왜냐하면", ["A","B"], 1))
        src = dict(question=" Q ", A="a", B="b", C="c", D="d", answer="2")
        text, answers, gold = prompt_and_choices("KMMLU/S", src)
        self.assertEqual(text, "Q\nA. a\nB. b\nC. c\nD. d\n정답：")
        self.assertEqual((answers, gold), (list("ABCD"), 1))
        self.assertEqual(encode_pair(Letters(), "a ", "b"), ([97], [32,32,98]))

    def test_superword_cannot_merge_the_prompt_with_its_candidate(self):
        class MergeAcrossBoundary(Letters):
            def encode(self, s, add_special_tokens=False):
                if s == "a b":
                    return types.SimpleNamespace(ids=[10])
                return super().encode(s, add_special_tokens)
        self.assertEqual(encode_pair(MergeAcrossBoundary(), "a", "b"), ([97], [32, 98]))

    def test_all_candidates_fit_and_scores(self):
        device = torch.device("cpu")
        model = ConstantModel()
        kwargs = (model, Letters(), "A")
        result = predict(*kwargs, ["ab","c"], device)
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["normalized_prediction"], 0)
        self.assertEqual(len(result["loglikelihood"]), 2)
        result = predict(*kwargs, ["x", "z" * 511], device)
        self.assertEqual((result["prediction"], result["failure"]), (-1, "context_overflow"))
