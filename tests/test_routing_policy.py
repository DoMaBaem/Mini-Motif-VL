import json
import math
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace

import torch

from data.multimodal import Samples
from models.decoder import DecoderConfig, Experts
from training.routing import ROUTING_CONFIG, RoutingMetrics, RoutingPolicy, backward_loss


class RoutingTest(unittest.TestCase):
    def test_approved_weights_and_uncentered_bias_update(self):
        cfg = json.loads(ROUTING_CONFIG.read_text())
        self.assertEqual(cfg["sequence_aux_weights"], [2.4e-4]+[2e-4]*3+[1e-4]*7)
        self.assertEqual(cfg["bias_update"],1e-3)
        blocks = [None]+[SimpleNamespace(ffn=SimpleNamespace(expert_bias=torch.zeros(8))) for _ in range(11)]
        counts = torch.tensor([[14,2,0,0,0,0,0,0]]*11)
        RoutingPolicy(ROUTING_CONFIG,"cpu").update(SimpleNamespace(blocks=blocks),counts)
        torch.testing.assert_close(blocks[1].ffn.expert_bias,torch.tensor([-0.001,0]+[0.001]*6))

    def test_accidental_one_layer_shift_is_rejected(self):
        cfg = json.loads(ROUTING_CONFIG.read_text())
        cfg["sequence_aux_weights"][:2] = reversed(cfg["sequence_aux_weights"][:2])
        with tempfile.TemporaryDirectory() as directory:
            wrong = Path(directory) / "routing.json"
            wrong.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "approved student layer"):
                RoutingPolicy(wrong, "cpu")

    def test_routes_entropy_and_imbalance_track_all_input_positions(self):
        moe = Experts(DecoderConfig(),1,42)
        with torch.no_grad():
            moe.router.weight.zero_()
            _,aux,counts,entropy=moe(torch.randn(2,3,768),routing_stats=True)
        metrics=RoutingMetrics("cpu")
        metrics.add(counts.repeat(11,1),entropy.repeat(11),aux.repeat(11)*0.0001)
        report=metrics.report()
        r=report["routing"]
        self.assertEqual(r["decoder_layers"],list(range(2,13)))
        self.assertEqual(r["routed_token_count"],[6]*11)
        self.assertAlmostEqual(sum(r["expert_assignment_fraction"][0]),1.)
        self.assertAlmostEqual(r["mean_gate_entropy_nats"][0],math.log(8),places=5)
        self.assertAlmostEqual(r["assignment_entropy_nats"][0],math.log(2),places=6)
        self.assertEqual(r["load_max_over_mean"][0],4.)
        self.assertAlmostEqual(r["load_cv"][0],math.sqrt(3))
        self.assertAlmostEqual(report["auxiliary_loss"],0.0011)

    def test_ce_and_aux_have_independent_denominators(self):
        ce=torch.tensor([3.,12.],requires_grad=True)
        aux=torch.tensor([2.,1.],requires_grad=True)
        loss=sum(backward_loss(ce[i],15,aux[i],2) for i in range(2))
        self.assertEqual(loss.item(),2.5)
        loss.backward()
        torch.testing.assert_close(ce.grad,torch.full((2,),1/15))
        torch.testing.assert_close(aux.grad,torch.tensor([.5,.5]))

    def test_fixed_epoch_uses_identical_examples_and_schedule(self):
        cfg=json.loads((ROUTING_CONFIG.parents[1]/"multimodal/stages.json").read_text())
        for stage,steps in (("alignment",1250),("joint",625),("sft",625)):
            n=cfg[stage]["epochs"]*cfg[stage]["examples"]
            source=Samples.__new__(Samples)
            source.paired=False
            source.rows=range(n)
            source.lengths=[1+(i%5) for i in range(n)]
            schedule=source.schedule(None)
            self.assertEqual(len(schedule),steps*16)
            self.assertEqual(len(set(i for i,_ in schedule)),n)
            self.assertEqual(schedule,source.schedule(steps))
            with self.assertRaises(ValueError):
                source.schedule(steps+1)
