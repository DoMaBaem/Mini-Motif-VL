"""Run a synthetic native-generation smoke test on the two public reference checkpoints."""
import argparse
import gc
import json
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageDraw

from data.teacher import MODEL, REVISION, Teacher
from evaluation.reference_models import SMOL, SMOL_REVISION
from evaluation.smolvlm import SmolGenerator


def check():
    image = Image.new("RGB", (256, 192), "white")
    ImageDraw.Draw(image).rectangle((70,35,180,145), fill="red")
    prompt = "What color is the square? Answer briefly."
    results = []
    for repo, revision, cls in [(SMOL,SMOL_REVISION,SmolGenerator),(MODEL,REVISION,Teacher)]:
        torch.cuda.reset_peak_memory_stats()
        generator = cls()
        if repo == SMOL:
            response, stats = generator.answer(image, prompt, 64)
        else:
            response, n, ended = generator.answer(image, prompt)
            stats = dict(generated_positions=n, generated_eos=ended)
        if not response.strip():
            raise RuntimeError(f"empty response from {repo}")
        results.append(dict(model=repo, revision=revision, response=response, **stats,
                            parameters=sum(p.numel() for p in generator.model.parameters()),
                            peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        del generator
        gc.collect()
        torch.cuda.empty_cache()
    return dict(scope="Synthetic red square, CUDA inference smoke test", image_wh=list(image.size),
                prompt=prompt, generation=dict(do_sample=False,num_beams=1,max_new_tokens=64), results=results,
                torch=str(torch.__version__), transformers=transformers.__version__, gpu=torch.cuda.get_device_name())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    report = check()
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2), flush=True)
