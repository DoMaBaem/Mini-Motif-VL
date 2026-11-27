"""Effective next-token targets shared by language, caption, SFT and KD stages."""
import torch
from torch.nn import functional as F


def multimodal_labels(before, prompt, response):
    if not response or len(before) + 49 + len(prompt) + len(response) > 512:
        raise ValueError("missing response or expanded sequence exceeds context")
    return [-100] * (len(before) + 49 + len(prompt)) + list(response)


def target_loss(logits, labels):
    prediction = logits[:, :-1].flatten(0, 1)
    targets = labels[:, 1:].flatten()
    n = targets.ne(-100).sum()
    if n.item() == 0:
        raise ValueError("batch has no supervised next-token positions")
    return F.cross_entropy(prediction.float(), targets, reduction="sum", ignore_index=-100), n


def cap_targets(labels, remaining):
    if remaining < 1:
        raise ValueError("target-token budget exhausted")
    labels = labels.clone()
    supervised = labels[:, 1:].ne(-100)
    rank = supervised.flatten().cumsum(0).view_as(supervised)
    labels[:, 1:].masked_fill_(rank > remaining, -100)
    return labels
