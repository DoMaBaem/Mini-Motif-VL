"""Compare against Motif's pinned Triton loss and backward using the CPU interpreter."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import torch

from data.language import file_hash
from models.decoder import sequence_auxiliary
from training.routing import ROUTING_CONFIG, RoutingPolicy, backward_loss

KERNEL_SHA256 = "a63cdf5f6639515e5bb7d3bcca6566ef065e8bdb0747126e562429af5f966175"


def compare(kernel):
    if file_hash(kernel) != KERNEL_SHA256 or os.environ.get("TRITON_INTERPRET") != "1":
        raise ValueError("requires the pinned Motif auxiliary kernel and TRITON_INTERPRET=1")
    spec = importlib.util.spec_from_file_location("upstream_motif_aux", kernel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    weights = RoutingPolicy(ROUTING_CONFIG,"cpu").weights
    rng = torch.Generator().manual_seed(42)
    ours, reference = [], []
    batch_targets = (3, 19, 7)
    ce_sums = torch.tensor([1.25, 10.3, 7.1], requires_grad=True)
    actual = expected = 0.
    for j, length in enumerate((5, 13, 9)):
        summed = upstream_sum = 0.
        for weight in weights:
            scores = torch.randn(2,length,8,generator=rng).sigmoid().requires_grad_()
            original = scores.detach().clone().requires_grad_()
            bias = torch.randn(8,generator=rng) * 0.1
            indices = (scores.detach()+bias).topk(2).indices
            loss, _, _ = sequence_auxiliary(scores,indices)
            upstream = module.sequence_wise_aux_loss_triton(original.view(-1,8),indices.view(-1,2),
                                                            8,2,2,length,weight.item())
            summed += weight * loss
            upstream_sum += upstream
            ours.append(scores)
            reference.append(original)
        actual += backward_loss(ce_sums[j],sum(batch_targets),summed,len(batch_targets))
        expected += ce_sums[j]/sum(batch_targets) + upstream_sum/len(batch_targets)
    grads = torch.autograd.grad(actual,[ce_sums,*ours])
    expected_grads = torch.autograd.grad(expected,[ce_sums,*reference])
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)
    for a,b in zip(grads,expected_grads):
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-4)
    return dict(motif_commit="f2cad4115bde073bc61dead4dce8db9711db0ab6",kernel_sha256=KERNEL_SHA256,
                mode="CPU Triton interpreter; synthetic forward/backward reduction parity",
                torch=str(torch.__version__),microbatches=3,sequences_per_microbatch=2,
                sequence_lengths=[5,13,9],effective_targets=list(batch_targets),moe_layers=len(weights),
                task_ce=(ce_sums.sum()/sum(batch_targets)).item(),
                reference_loss=expected.item(),student_loss=actual.item(),
                absolute_loss_difference=abs((actual-expected).item()),
                max_abs_router_score_gradient_difference=max((a-b).abs().max().item()
                                                             for a,b in zip(grads[1:],expected_grads[1:])),
                max_abs_task_ce_gradient_difference=(grads[0]-expected_grads[0]).abs().max().item())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kernel",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    report=compare(args.kernel)
    with args.output.open("x") as out:
        json.dump(report,out,indent=2)
        out.write("\n")
    print(json.dumps(report,indent=2),flush=True)
