"""Expose one warmed checkpoint operator to Nsight Compute per invocation."""
import argparse
import json
from pathlib import Path

import torch

from analysis.kernel_profile import observe_checkpoint
from data.language import file_hash


def profile(model, role):
    published = json.loads(Path(f"results/final-evaluation/{model}-operator-profile.json").read_text())
    checkpoint = Path(published["checkpoint"])
    if file_hash(checkpoint) != published["checkpoint_sha256"]:
        raise ValueError(f"Unexpected checkpoint for {model}")

    def collect(functions, saved, backend):
        op = functions[role]
        for _ in range(20):
            op()
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile():
            op()
            torch.cuda.synchronize()

    observe_checkpoint(checkpoint, collect)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=("b0", "c4"))
    cli.add_argument("role")
    args = cli.parse_args()
    profile(args.model, args.role)
