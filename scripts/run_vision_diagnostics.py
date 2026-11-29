"""Analyze the six prescribed points in the completed individual Vision runs."""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("b0", "a1", "f2", "r1", "r2")
LANDSCAPE = ("b0", "r1", "r2")
PERCENTAGES = (0, 10, 25, 50, 75, 100)


def checkpoints(results):
    by_progress = {}
    for model in MODELS:
        report = json.loads((results / f"{model}.json").read_text())
        run = Path(report["run"])
        setup = json.loads((run / "run.json").read_text())
        limit = setup["full_steps"]
        if setup["pilot"] or limit != setup["limit"] or report["final_validation"]["step"] != limit:
            raise ValueError(f"{model}: expected completed full training")
        for percentage in PERCENTAGES:
            step = math.ceil(limit * percentage / 100)
            if percentage == 0:
                checkpoint = run / "cp-0.pt"
            elif percentage == 100:
                checkpoint = Path(report["checkpoint"])
            else:
                checkpoint = run / f"step-{step:06}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            by_progress[percentage, model] = (step, checkpoint)
    return by_progress


def compute(tag, module, options, output, evidence, expected=None):
    def verify(folder):
        for name in evidence:
            if not (folder / name).stat().st_size:
                raise ValueError(f"empty result: {folder / name}")
        if expected:
            summary = json.loads((folder / "summary.json").read_text())
            if any(summary[key] != value for key, value in expected.items()):
                raise ValueError(f"wrong checkpoint for {folder}")

    if output.exists():
        verify(output)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        subprocess.run(["bash", "scripts/run_logged.sh", tag, sys.executable, "-m", module,
                        *map(str, options), "--output", str(stage)], check=True)
        verify(stage)
        stage.rename(output)


def main(args):
    chosen = checkpoints(args.results)
    if args.list_checkpoints:
        for (percent, model), (step, path) in chosen.items():
            print(model, percent, step, path)
        return
    reps = args.runs / "representations"
    fixed_ids = Path("results/representation-pilot-20261128/val-ids.txt")
    for percent in PERCENTAGES:
        grid = args.output / f"landscape-{percent:03}pct"
        for model in MODELS:
            step, path = chosen[percent, model]
            tag = f"{model}-full-{percent:03}pct"
            folder = reps / tag
            compute(tag+"-repr", "analysis.vision_representations", ["--checkpoint", path], folder,
                    ["summary.json", "singular-values.npz", "val-ids.txt"],
                    {"step": step, "checkpoint": str(path), "image_count": 256})
            if (folder / "val-ids.txt").read_bytes() != fixed_ids.read_bytes():
                raise ValueError(f"VAL sample changed in {folder}")
            if model in LANDSCAPE:
                compute(tag+"-landscape", "analysis.vision_landscape",
                        ["--checkpoint", path, "--sample-manifest", fixed_ids, "--data", "data-cache/imagenet100"],
                        grid / model, ["surface.csv", "summary.json"],
                        {"checkpoint_step": step, "checkpoint": str(path)})
        # The renderer verifies every surface checksum, common VAL IDs, steps and grid centers.
        if not (grid / "landscape.png").is_file():
            subprocess.run(["bash", "scripts/run_logged.sh", f"full-landscape-{percent:03}pct-figure",
                            sys.executable, "-m", "analysis.landscape_figure", "--root", str(grid)], check=True)
    compute("full-representation-figures", "analysis.representation_figures",
            ["--root", reps, "--title", "Vision pretraining"], args.output / "representations",
            ["hidden.csv", "attention.csv", "weights.csv", "provenance.json", "val-ids.txt",
             "spectra.png", "attention.png", "outliers.png"])
    subprocess.run([sys.executable, "-m", "analysis.vision_mapping_outliers",
                    "--representations", str(args.output / "representations"),
                    "--output", str(args.output / "mapping-outliers-cpu"),
                    "--device", "cpu"], check=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=Path("results/vision-full-20261128"))
    cli.add_argument("--runs", type=Path, default=Path("runs/vision-diagnostics-20261128"))
    cli.add_argument("--output", type=Path, default=Path("results/vision-diagnostics-20261128"))
    cli.add_argument("--list-checkpoints", action="store_true")
    main(cli.parse_args())
