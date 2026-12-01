"""Plot full-run validation Tokens@Loss and savings from the vision curve summary."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(summary, output):
    with summary.open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    variants = [row["variant"] for row in rows]
    if variants.count("b0") != 1 or len(variants) != len(set(variants)):
        raise ValueError("Expected distinct variants including the B0 baseline")
    if any(row["phase"] != "full" for row in rows):
        raise ValueError("Tokens@Loss requires scheduled full-run validations")

    fig, axes = plt.subplots(1, 2, figsize=(8.1, 5.6), sharey=True, layout="constrained")
    labels = {"gstar": "G*", "deit-s16": "DeiT-S/16"}
    axes[0].set_yticks(range(len(rows)), [labels.get(v, v.upper()) for v in variants])
    axes[0].set_ylim(len(rows) - 0.45, -0.65)
    observed = {ax: set() for ax in axes}

    for number, color, marker, offset in [(1, "#25637e", "o", -0.16), (2, "#a1481c", "D", 0.16)]:
        thresholds = {float(row[f"threshold_{number}"]) for row in rows}
        if len(thresholds) != 1:
            raise ValueError("Cannot compare runs with different validation thresholds")
        label = f"Validation CE ≤ {thresholds.pop():.2f}"
        for ax, column, scale in zip(axes, ["patch_tokens_at_L", "saving_L"], [1e-6, 100]):
            values = [float(row[f"{column}{number}"]) * scale if row[f"{column}{number}"] else math.nan
                      for row in rows]
            positions = [i + offset for i in range(len(rows))]
            observed[ax].update(v for v in values if math.isfinite(v))
            ax.scatter(values, positions, marker=marker, s=32, color=color, zorder=3, label=label)
            for value, pos in zip(values, positions):
                if math.isnan(value):
                    # Keep missing measurements distinct from a measured zero saving.
                    ax.text(0.02, pos, "N/A", transform=ax.get_yaxis_transform(),
                            va="center", fontsize=7, color=color)

    for ax, title in zip(axes, ["Patch tokens to threshold (millions)", "Token saving relative to B0 (%)"]):
        ax.set_xlabel(title)
        ax.grid(axis="x", color="#dddddd", linewidth=0.7)
        ax.grid(axis="y", color="#eeeeee", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.12)
        if 0 < len(observed[ax]) <= 4:
            ticks = sorted(observed[ax])
            ax.set_xticks(ticks, [f"{tick:.2f}" for tick in ticks])
    axes[1].axvline(0, linewidth=0.8, color="#888888")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False,
                   borderaxespad=0, columnspacing=1.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(args.summary, args.output)
