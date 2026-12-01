"""Plot CUDA-event times for selected operators at the final B0 and C4 checkpoints."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot(root):
    variants = ("b0", "c4")
    profiles = {
        variant: json.loads((root / f"{variant}-operator-profile.json").read_text())
        for variant in variants
    }
    selected = json.loads((root / "selection.json").read_text())["vision"]
    baseline = profiles["b0"]
    fields = ("step", "batch", "input_hw", "backend", "dtype", "gpu", "warmup", "repeats", "measurement")
    for variant, profile in profiles.items():
        if profile["checkpoint_sha256"] != selected[variant]:
            raise ValueError(f"{variant}: profile differs from the selected Vision checkpoint")
        if any(profile[key] != baseline[key] for key in fields):
            raise ValueError("profile measurement conditions differ")

    shared = ["L7.attention.window", "L8.attention.global", "L8.ffn"]
    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    try:
        for variant, color, offset, residual, residual_y in (
            ("b0", "#225E88", -0.18, "residual_add", 3.2),
            ("c4", "#B55424", 0.18, "residual_post_mix", 4.0),
        ):
            profile = profiles[variant]
            positions = [i + offset for i in range(len(shared))] + [residual_y]
            values = []
            for key in [*shared, residual]:
                op = profile["operators"][key]
                value = op["median_us"]
                if not math.isfinite(value) or value <= 0 or op["samples"] != profile["repeats"]:
                    raise ValueError(f"{variant}: invalid latency sample for {key}")
                values.append(value)
            bars = ax.barh(positions, values, height=0.31, color=color, label=variant.upper())
            ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
        ax.set_yticks([0, 1, 2, 3.2, 4.0], ["L7 window attention", "L8 global attention", "L8 FFN",
                                            "B0 residual add", "C4 residual post-mix"])
        ax.invert_yaxis()
        ax.axhline(2.65, color="#BCC3C7", lw=0.8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.22)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.margins(x=0.12)
        ax.set_xlabel("Median isolated operator latency (µs)")
        ax.legend(loc="lower right", frameon=False)
        fig.suptitle("Vision operator latency at the final checkpoints", fontsize=15)
        ax.set_title(f"Step {baseline['step']:,}  ·  Batch {baseline['batch']}  ·  "
                     f"{baseline['input_hw'][0]} × {baseline['input_hw'][1]}  ·  "
                     f"{baseline['repeats']} timed repetitions", fontsize=10)
        fig.savefig(root / "operator-latency.png", dpi=180)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results/final-evaluation"))
    plot(cli.parse_args().root)
