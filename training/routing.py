"""Sequence-wise MoE loss and optimizer-update diagnostics for the shared decoder."""
import json
import math
from pathlib import Path

import torch

ROUTING_CONFIG = Path(__file__).resolve().parents[1] / "configs/language/motif-routing.json"


class RoutingPolicy:
    def __init__(self, path, device):
        values = json.loads(path.read_text())
        weights = values["sequence_aux_weights"]
        self.bias_rate = values["bias_update"]
        if len(weights) != 11 or any(not math.isfinite(x) or x < 0 for x in (*weights, self.bias_rate)):
            raise ValueError("expected 11 nonnegative finite MoE layer weights and a finite nonnegative bias rate")
        canonical = json.loads(ROUTING_CONFIG.read_text())
        if weights != canonical["sequence_aux_weights"] or self.bias_rate != canonical["bias_update"]:
            raise ValueError("routing policy differs from the approved student layer weights or bias update")
        self.weights = torch.tensor(weights, device=device, dtype=torch.float32)

    @torch.no_grad()
    def update(self, decoder, counts):
        for block, count in zip(decoder.blocks[1:], counts.float()):
            block.ffn.expert_bias.add_((count.mean() - count).sign(), alpha=self.bias_rate)


def backward_loss(ce_sum, targets, weighted_aux, microbatches):
    # Motif train.py:1113–1122; single device (DP=CP=1).
    return ce_sum / targets + weighted_aux / microbatches


class RoutingMetrics:
    def __init__(self, device):
        self.counts = torch.zeros(11, 8, dtype=torch.long, device=device)
        self.entropies = torch.zeros(11, dtype=torch.float64, device=device)
        self.aux = torch.zeros(11, dtype=torch.float64, device=device)
        self.microbatches = 0

    @torch.no_grad()
    def add(self, counts, gate_entropy_sum, weighted_aux):
        self.counts += counts
        self.entropies += gate_entropy_sum
        self.aux += weighted_aux.detach()
        self.microbatches += 1

    def report(self):
        totals = self.counts.sum(1)
        if self.microbatches == 0 or (totals == 0).any().item():
            raise ValueError("empty routing observation")
        rates = self.counts.double() / totals[:, None]
        mean = self.counts.double().mean(1)
        aux = self.aux / self.microbatches
        return dict(auxiliary_loss=aux.sum().item(), routing=dict(
            decoder_layers=list(range(2, 13)), expert_ids=list(range(8)), top_k=2,
            weighted_auxiliary_loss_by_layer=aux.tolist(), expert_assignments=self.counts.tolist(),
            routed_token_count=(totals // 2).tolist(), expert_assignment_fraction=rates.tolist(),
            mean_gate_entropy_nats=(self.entropies / (totals / 2)).tolist(),
            assignment_entropy_nats=(-torch.special.xlogy(rates, rates).sum(1)).tolist(),
            load_max_over_mean=(self.counts.amax(1) / mean).tolist(),
            load_cv=(self.counts.double().std(dim=1, correction=0) / mean).tolist()))
