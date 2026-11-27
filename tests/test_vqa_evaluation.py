import unittest

from evaluation.visual import summarize
from evaluation.vqa_metrics import anls, consensus, prompt


class ExternalScores(unittest.TestCase):
    def test_vqa_annotator_consensus(self):
        for matches, expected in [(0,0),(1,.3),(2,.6),(3,.9),(4,1)]:
            refs=["yes"]*matches+["no"]*(10-matches)
            self.assertAlmostEqual(consensus("yes", refs, str.lower), expected)

    def test_docvqa_similarity(self):
        self.assertEqual(anls("AB", ["aC","XX"]), .5)
        self.assertEqual(anls("x", ["abc"]), 0)
        self.assertEqual(anls("  New  York", ["new york"]), 1)

    def test_circular_groups_and_failures(self):
        rows=[dict(id=i, group=g, task="K-MMBench", score=s, failure=f)
              for i,g,s,f in [(1,"1",1,None),(1000001,"1",0,"context_overflow"),(2,"2",1,None)]]
        meta=summarize(rows)["K-MMBench"]
        self.assertEqual((meta["score"],meta["scoring_denominator"],meta["row_count"]), (.5,2,3))
        self.assertAlmostEqual(meta["context_overflow_fraction"],1/3)

    def test_native_template_excludes_empty_options(self):
        row=dict(task="K-MMBench",hint=None,question="색상은?",options={"C":"nan","B":"초록","A":"빨강"})
        rendered, limit=prompt(row)
        self.assertEqual(limit,8)
        self.assertEqual(rendered,"질문: 색상은?\nOptions:\nA. 빨강\nB. 초록\n\n주어진 선택지 중 해당 옵션의 문자로 바로 답하세요.")
