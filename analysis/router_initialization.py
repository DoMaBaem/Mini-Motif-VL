"""Compare the eleven actual CP-0 router tensors with Torchtitan v0.2.0's initializer."""
import argparse
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from data.language import file_hash
from models.vision import seeded_generator

UPSTREAM_SHA256 = "4900730bca3a70bf6deeea22217731e022c78016b3165bcbc9ea34e7a477542c"


def compare(source, checkpoint):
    if file_hash(source) != UPSTREAM_SHA256:
        raise ValueError("expected the pinned torchtitan v0.2.0 torchtitan/models/moe/moe.py")
    router = next(n for n in ast.parse(source.read_text()).body
                  if isinstance(n, ast.ClassDef) and n.name == "TokenChoiceTopKRouter")
    method = next(n for n in router.body if isinstance(n, ast.FunctionDef) and n.name == "init_weights")
    scope = {"nn": nn}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
    cp = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if cp["step"] != 0 or cp["targets"] != 0:
        raise ValueError("requires the untrained CP-0")
    differences = {}
    for i in range(1, 12):
        actual = cp["model"][f"blocks.{i}.ffn.router.weight"]
        weight = torch.empty_like(actual)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(seeded_generator(cp["provenance"]["seed"], f"decoder.{i}.router").get_state())
            scope["init_weights"](SimpleNamespace(gate=SimpleNamespace(weight=weight)), 0.02 / math.sqrt(2 * (i + 1)))
        differences[i + 1] = (actual - weight).abs().max().item()
    if any(differences.values()):
        raise ValueError(f"router initialization differs from upstream: {differences}")
    return dict(source="pytorch/torchtitan v0.2.0, torchtitan/models/moe/moe.py",
                source_sha256=UPSTREAM_SHA256, checkpoint_sha256=file_hash(checkpoint), seed=cp["provenance"]["seed"],
                torch=str(torch.__version__), max_absolute_difference_by_student_layer=differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
