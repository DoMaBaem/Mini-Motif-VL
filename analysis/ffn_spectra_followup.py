"""Compare matched SwiGLU and Gated PolyNorm FFN weight spectra from the Vision runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


STEPS = (0, 1875, 4688, 9375, 14063, 18750)
LAYERS = range(1, 9)
PROJECTIONS = ("gate", "up", "down")
METRICS = ("stable_rank", "spectral_entropy_nats")


def measured_weights(root):
    source = root / "diagnostics" / "representations"
    ids_hash = hashlib.sha256((source / "val-ids.txt").read_bytes()).hexdigest()
    provenance = json.loads((source / "provenance.json").read_text())
    weights = {}
    with (source / "weights.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            model, step, layer = row["model"], int(row["step"]), int(row["layer"])
            projection = row["weight"].removeprefix("ffn.")
            if model not in ("B0", "F2") or projection not in PROJECTIONS:
                continue
            key = (model, step, layer, projection)
            shape = (384, 1024) if projection == "down" else (1024, 384)
            if (key in weights or (int(row["rows"]), int(row["cols"])) != shape
                    or row["valid_matrices"] != "1" or row["total_matrices"] != "1"):
                raise ValueError(f"Invalid measurement for {key}")
            weights[key] = {metric: float(row[metric]) for metric in METRICS}
            if not all(np.isfinite(list(weights[key].values()))):
                raise ValueError(f"Non-finite measurement for {key}")

    for model in ("B0", "F2"):
        report = json.loads((root / f"{model.lower()}.json").read_text())
        records = [r for r in provenance if str(Path(r["checkpoint"]).parent) == report["run"]]
        if (sorted(r["step"] for r in records) != list(STEPS) or
                any(r["val_ids_sha256"] != ids_hash or r["image_count"] != 256 or
                    r["val_sha256"] != report["split_hashes"]["val"] or
                    r["dataset_revision"] != report["data_revision"] for r in records)):
            raise ValueError(f"Unmatched six-checkpoint provenance for {model}")
        if next(r for r in records if r["step"] == STEPS[-1])["checkpoint_sha256"] != report["checkpoint_sha256"]:
            raise ValueError(f"Final checkpoint mismatch for {model}")
    expected = {(m, s, l, p) for m in ("B0", "F2") for s in STEPS for l in LAYERS for p in PROJECTIONS}
    if set(weights) != expected:
        raise ValueError("Incomplete or unexpected FFN spectrum measurements")
    return weights


def export(root, output):
    weights = measured_weights(root)
    coordinates = [(step, 8) for step in STEPS] + [(STEPS[-1], layer) for layer in LAYERS]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "ffn-spectra.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["step", "layer", "projection"] +
                        [f"{model}_{metric}" for metric in METRICS for model in ("b0", "f2")])
        for step, layer in dict.fromkeys(coordinates):
            for projection in PROJECTIONS:
                writer.writerow([step, layer, projection] + [
                    weights[model, step, layer, projection][metric]
                    for metric in METRICS for model in ("B0", "F2")
                ])

    fig, axes = plt.subplots(2, 1, figsize=(10.4, 4.4), layout="constrained")
    fig.suptitle("FFN weight spectra: Gated PolyNorm (F2) minus SwiGLU (B0)",
                 fontsize=14, fontweight="semibold")
    ticks = ["0%", "10%", "25%", "50%", "75%", "100%"] + [f"L{layer}" for layer in LAYERS]
    for ax, metric, title, digits in zip(axes, METRICS,
            ("Difference in stable rank", "Difference in spectral entropy (nats)"), (1, 2)):
        delta = np.array([[weights["F2", step, layer, p][metric] - weights["B0", step, layer, p][metric]
                           for step, layer in coordinates] for p in PROJECTIONS])
        limit = max(float(np.abs(delta).max()), 1e-12)
        ax.imshow(delta, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        for (y, x), value in np.ndenumerate(delta):
            label = f"{value:.{digits}f}" if round(value, digits) else f"{0:.{digits}f}"
            ax.text(x, y, label, ha="center", va="center", fontsize=8.5,
                    color="white" if abs(value) > 0.55 * limit else "#17202a")
        ax.axvline(len(STEPS) - 0.5, color="white", linewidth=3.0)
        ax.set(yticks=range(3), yticklabels=["Gate", "Up", "Down"],
               xticks=range(len(ticks)), xticklabels=ticks)
        ax.set_title(title, loc="left", fontsize=11)
        ax.tick_params(length=0, pad=4)
        ax.spines[:].set_visible(False)
    axes[-1].set_xlabel("L8 at training checkpoints (left)     |     Layers at the final checkpoint (right)")
    fig.savefig(output / "ffn-spectra.png", dpi=220, facecolor="white")
    fig.savefig(output / "ffn-spectra.pdf", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results/vision-full-20261128"))
    cli.add_argument("--output", type=Path, default=Path("results/analysis-followup-20261202"))
    args = cli.parse_args()
    export(args.root, args.output)
