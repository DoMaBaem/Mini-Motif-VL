import unittest

from training.exam_rationale import parse_response


class RationaleFormatTest(unittest.TestCase):
    def test_answer_is_extracted_only_from_first_line(self):
        self.assertEqual(parse_response("정답: 3\n풀이: 2번 조건과 구별된다.", "mcq"), ("3", "2번 조건과 구별된다."))
        self.assertEqual(parse_response("풀이: 4\n정답: 4", "mcq"), (None, ""))
        self.assertEqual(parse_response("정답: 6\n풀이: 계산 결과다.", "mcq")[0], None)
        self.assertEqual(parse_response("정답: 147\n풀이: 계산 결과다.", "integer")[0], "147")
        self.assertEqual(parse_response("정답: 1\n풀이:    ", "mcq"), ("1", ""))
