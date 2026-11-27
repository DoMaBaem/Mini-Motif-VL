import unittest
from collections import Counter

from data.language import training_blocks


class BudgetTests(unittest.TestCase):
    def test_full_target_schedule(self):
        rows = training_blocks()
        self.assertEqual(len(rows) % (20 * 16), 0)
        by_lang = Counter()
        sequence_count = len(rows) // 20
        for i, (language, start, end) in enumerate(rows, 1):
            self.assertTrue(0 < end-start <= 511)
            by_lang[language] += end-start
            if i % sequence_count == 0:
                interval = i // sequence_count
                self.assertEqual(by_lang, {"ko": 3_500_000*interval, "en": 1_500_000*interval})
        for language in by_lang:
            cursor = 0
            for start, end in sorted((a,b) for lang,a,b in rows if lang==language):
                self.assertEqual(cursor,start)
                cursor=end

    def test_cp5_two_branches_share_order_and_target_budget(self):
        from data.multimodal import Samples
        branches = []
        for first,second in (([10,1,2,4],[1,1,2,4]),([1,1,2,4],[10,1,2,4])):
            data = Samples.__new__(Samples)
            data.paired = True
            data.rows = [None]*4
            data.lengths, data.other_lengths = first, second
            branches.append(data.schedule(None))
        self.assertEqual([sum(n for _,n in branch) for branch in branches],[8,8])
        order = [i for i,_ in max(branches,key=len)]
        for branch in branches:
            self.assertEqual([i for i,_ in branch], order[:len(branch)])
