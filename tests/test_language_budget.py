import unittest
from collections import Counter

from data.language import BUDGETS, CHECKPOINT_TARGETS, VALIDATION_INTERVAL, require_final_cp1, training_blocks
from training.config import TrainingConfig
from training.vision import learning_rate


class BudgetTests(unittest.TestCase):
    def test_full_target_schedule(self):
        rows = training_blocks()
        self.assertEqual(len(rows), 391_680)
        self.assertEqual(BUDGETS, {"train":(140_000_000,60_000_000),"val":(350_000,150_000),"test":(350_000,150_000)})
        expected = [n*1_000_000 for n in (10,20,50,75,100,150,200)]
        self.assertEqual(list(CHECKPOINT_TARGETS), expected)
        self.assertEqual(VALIDATION_INTERVAL, 10_000_000)
        by_lang = Counter()
        checkpoints, validations = [], []
        for i,(language,start,end) in enumerate(rows,1):
            self.assertTrue(0 < end-start <= 511)
            by_lang[language] += end-start
            if i % 16 == 0:
                total = sum(by_lang.values())
                if total in expected:
                    checkpoints.append(total)
                    self.assertEqual(by_lang, {"ko":total*7//10,"en":total*3//10})
                if total % VALIDATION_INTERVAL == 0:
                    validations.append(total)
        self.assertEqual(checkpoints, expected)
        self.assertEqual(validations, list(range(10_000_000,200_000_001,10_000_000)))
        self.assertEqual(by_lang, {"ko":140_000_000,"en":60_000_000})
        for language in by_lang:
            cursor = 0
            for start,end in sorted((a,b) for lang,a,b in rows if lang==language):
                self.assertEqual(cursor,start)
                cursor=end
        steps = len(rows)//16
        config = TrainingConfig()
        self.assertEqual(steps,24_480)
        self.assertEqual(round(steps*config.warmup_fraction),1224)
        self.assertAlmostEqual(learning_rate(1224,steps,config),config.peak_lr)
        self.assertAlmostEqual(learning_rate(steps,steps,config),config.min_lr)
        self.assertGreater(learning_rate(steps//2,steps,config),config.min_lr)

    def test_only_final_200m_is_eligible_for_downstream_stages(self):
        setup={"steps":24480,"data":{"budgets":{"train":[140_000_000,60_000_000]}}}
        require_final_cp1({"step":24480,"targets":200_000_000,"provenance":setup})
        for checkpoint in ({"step":12240,"targets":100_000_000,"provenance":setup},
                           {"step":12240,"targets":100_000_000,"provenance":{"steps":12240}},
                           {"step":24480,"targets":200_000_000,"provenance":{"steps":24480,"data":{"budgets":{"train":[70_000_000,30_000_000]}}}}):
            with self.assertRaisesRegex(ValueError, "200M"):
                require_final_cp1(checkpoint)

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
