"""Run a synthetic native-generation smoke test on the public comparison checkpoint."""
import argparse
import gc
import json
from pathlib import Path

import torch
import transformers

from evaluation.generation_profile import PROFILE_PROMPT, reference_image
from evaluation.reference_models import SMOL, SMOL_REVISION
from evaluation.smolvlm import SmolGenerator


def check(include_historical_teacher=False):
    image = reference_image()
    prompt = PROFILE_PROMPT
    results = []
    models=[(SMOL,SMOL_REVISION,SmolGenerator)]
    if include_historical_teacher:
        from data.teacher import MODEL, REVISION, Teacher
        models.append((MODEL,REVISION,Teacher))
    for repo, revision, cls in models:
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
    cli.add_argument("--include-historical-teacher",action="store_true",help="Also reproduce the earlier Teacher pilot")
    args = cli.parse_args()
    report = check(args.include_historical_teacher)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2), flush=True)
