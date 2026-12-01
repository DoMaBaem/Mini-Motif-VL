"""Summarize six measured Vision checkpoints without loading models or running inference."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

MODELS = ("B0", "A1", "F2", "R1", "R2")
STEPS = (0, 1875, 4688, 9375, 14063, 18750)
PERCENT = (0, 10, 25, 50, 75, 100)
RANKS = ("stable_rank", "spectral_entropy_nats", "energy_effective_rank", "normalized_spectral_entropy")
PROJECTIONS = ("q", "k", "v", "out", "noise_q")
COLORS = ("#155B86", "#BC4C2A", "#007C69", "#8A5297", "#7E691D")
MARKERS = ("o", "s", "^", "D", "v")
SOURCE = Path("results/vision-full-20261128/diagnostics/representations")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def input_evidence(root):
    files = ("weights.csv", "hidden.csv", "attention.csv", "provenance.json", "val-ids.txt")
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    ids = (root / "val-ids.txt").read_text().splitlines()
    records = json.loads((root / "provenance.json").read_text())
    observed = {(Path(r["checkpoint"]).parent.name.split("-")[0].upper(), r["step"]) for r in records}
    if len(set(ids)) != 256 or len(records) != 30 or observed != {(m, s) for m in MODELS for s in STEPS}:
        raise ValueError("unexpected VAL IDs or checkpoint coverage")
    if (len({r["checkpoint_sha256"] for r in records}) != 30
            or any(r["val_ids_sha256"] != hashes["val-ids.txt"] or r["image_count"] != 256 for r in records)):
        raise ValueError("inconsistent checkpoint or sample provenance")
    return hashes


def trajectories(root):
    rank_groups = defaultdict(dict)
    entropy_groups = defaultdict(dict)
    for filename, count in (("weights.csv", 1968), ("hidden.csv", 240), ("attention.csv", 336)):
        rows = read_rows(root / filename)
        if len(rows) != count:
            raise ValueError(f"unexpected row count in {filename}")
        for row in rows:
            model, step, layer = row["model"], int(row["step"]), int(row["layer"])
            if model not in MODELS or step not in STEPS or layer not in range(1, 9):
                raise ValueError(f"unknown model, step or layer in {filename}")
            if filename == "attention.csv":
                if model not in ("A1", "B0"):
                    continue
                scope = "global" if layer in (4, 8) else "window"
                if row["scope"] != scope or int(row["undefined"]) or int(row["valid"]) != 256 * 6 * 196:
                    raise ValueError("unexpected mask or query count in the fixed VAL sample")
                group = entropy_groups[model, step, scope, row["map"]]
            else:
                name = "hidden"
                if filename == "weights.csv":
                    name = row["weight"].removeprefix("attention.")
                    if name not in PROJECTIONS:
                        continue
                    if (row["rows"], row["cols"]) != ("384", "384"):
                        raise ValueError(f"unexpected projection shape for {name}")
                expected = "256" if name == "hidden" else "1"
                if row["valid_matrices"] != expected or row["total_matrices"] != expected:
                    raise ValueError("incomplete matrix statistics")
                group = rank_groups[model, step, name]
            if layer in group:
                raise ValueError(f"duplicate layer for {row}")
            group[layer] = row

    ranks, entropies = [], []
    for model in MODELS:
        for step, progress in zip(STEPS, PERCENT):
            common = dict(model=model, step=step, progress_pct=progress)
            projections = PROJECTIONS if model == "A1" else PROJECTIONS[:-1]
            for name in (*projections, "hidden"):
                layers = rank_groups[model, step, name]
                if set(layers) != set(range(1, 9)):
                    raise ValueError(f"incomplete layers for {model}, {step}, {name}")
                values = {k: fmean(float(r[k]) for r in layers.values()) for k in RANKS}
                if not all(math.isfinite(v) for v in values.values()):
                    raise ValueError("undefined rank or entropy")
                ranks.append(dict(**common, matrix=name, rows=196 if name == "hidden" else 384,
                                  cols=384, layers="1-8", **values))
            if model not in ("A1", "B0"):
                continue
            maps = ("mha",) if model == "B0" else ("signal", "noise", "abs_difference")
            for scope, layers in (("window", (1, 2, 3, 5, 6, 7)), ("global", (4, 8))):
                for name in maps:
                    by_layer = entropy_groups[model, step, scope, name]
                    if set(by_layer) != set(layers):
                        raise ValueError(f"incomplete {scope} attention layers")
                    entropy = fmean(float(r["entropy"]) for r in by_layer.values())
                    if not 0 <= entropy <= 1:
                        raise ValueError(f"invalid normalized attention entropy: {entropy}")
                    entropies.append(dict(**common, scope=scope, map=name,
                                          layers=",".join(map(str, layers)), normalized_entropy=entropy))
    return ranks, entropies


def save_figure(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def style(ax):
    ax.set_xticks(PERCENT)
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)


def plot_rank(rows, folder):
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True)
    fig.subplots_adjust(left=.09, right=.98, top=.84, bottom=.10, hspace=.54, wspace=.25)
    fig.suptitle("Attention projection and block-output spectra during Vision training", fontsize=15, y=.995)
    panels = [("q", "stable_rank", "Query projections"), ("k", "stable_rank", "Key projection"),
              ("v", "stable_rank", "Value projection"), ("out", "stable_rank", "Output projection"),
              ("hidden", "stable_rank", "Block output · stable rank"),
              ("hidden", "normalized_spectral_entropy", "Block output · normalized spectral entropy")]
    handles = []
    for ax, (name, metric, title) in zip(axes.flat, panels):
        for model, color, marker in zip(MODELS, COLORS, MARKERS):
            values = [r[metric] for r in rows if r["model"] == model and r["matrix"] == name]
            line, = ax.plot(PERCENT, values, color=color, marker=marker, markersize=4, label=model)
            if name == "q":
                handles.append(line)
        if name == "q":
            values = [r[metric] for r in rows if r["matrix"] == "noise_q"]
            line, = ax.plot(PERCENT, values, "--", marker="x", color=COLORS[1], label="A1 noise Q")
            handles.append(line)
        style(ax)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Stable rank" if metric == "stable_rank" else "H / log(196)")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .959), ncol=6, frameon=False)
    fig.text(.52, .895, "Equal mean of layers 1–8  ·  Projections 384 × 384  ·  Hidden 196 × 384 per VAL image (n = 256)",
             ha="center", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Training progress (%)")
    fig.text(.5, .007, "Source: results/vision-full-20261128/diagnostics/representations/{weights,hidden}.csv", ha="center", fontsize=8)
    save_figure(fig, folder, "rank-trajectory")


def plot_attention(rows, folder):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), sharey=True)
    fig.subplots_adjust(left=.09, right=.99, top=.70, bottom=.22, wspace=.12)
    fig.suptitle("Normalized attention entropy during Vision training", fontsize=15)
    for ax, scope, title in zip(axes, ("window", "global"),
                                ("Window · layers 1, 2, 3, 5, 6, 7", "Global · layers 4, 8")):
        for name, label, color, marker in zip(("mha", "signal", "noise", "abs_difference"),
                ("B0 MHA", "A1 signal", "A1 noise", "A1 normalized |difference|"), COLORS, MARKERS):
            values = [r["normalized_entropy"] for r in rows if r["scope"] == scope and r["map"] == name]
            ax.plot(PERCENT, values, marker=marker, color=color,
                    linestyle="--" if name == "abs_difference" else "-", markersize=4, label=label)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Training progress (%)")
        style(ax)
    axes[0].set_ylabel("Entropy / log(valid keys)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.52, .905),
               ncol=4, frameon=False)
    fig.text(.5, .02, "Equal layer mean within each scope · fixed 256 VAL images · Source: "
             "results/vision-full-20261128/diagnostics/representations/attention.csv", ha="center", fontsize=8)
    save_figure(fig, folder, "attention-trajectory")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=SOURCE)
    cli.add_argument("--output", type=Path, default=Path("results/analysis-followup-20261202"))
    args = cli.parse_args()
    hashes = input_evidence(args.root)
    ranks, entropies = trajectories(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "rank-trajectory.csv", ranks)
    write_csv(args.output / "attention-trajectory.csv", entropies)
    plot_rank(ranks, args.output)
    plot_attention(entropies, args.output)
    (args.output / "representation-trajectory-inputs.json").write_text(json.dumps({
        "source": str(args.root), "sha256": hashes, "steps": STEPS, "progress_pct": PERCENT,
        "aggregation": "Arithmetic mean across the listed layers. Hidden metrics first averaged over 256 individual images.",
        "rank_definitions": "For p_i = sigma_i^2 / sum(sigma^2): stable rank = 1/max(p), H = -sum(p log p), energy effective rank = exp(H) per matrix, normalized H = H/log(min(rows,cols)).",
        "differential": "A1 q is the signal Q; noise_q is a separate projection; K, V and O are shared. abs_difference is row-normalized |signal - lambda * noise|.",
    }, indent=2) + "\n")
