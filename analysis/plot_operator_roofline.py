"""Plot matrix-product work per measured warm-cache DRAM byte for B0 and C4."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(source, output):
    report = json.loads(source.read_text())
    refs = report["references"]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    x = np.geomspace(16, 720, 240)
    roof = np.minimum(x * refs["copy_gb_s"] / 1000, refs["bf16_gemm_tflop_s"])
    ax.plot(x, roof, color="#485668", linewidth=1.8, label="Measured copy / BF16 GEMM reference")
    markers = {"L7.attention.window": "o", "L8.attention.global": "s", "L8.ffn": "^"}
    names = {"L7.attention.window": "L7 window", "L8.attention.global": "L8 global", "L8.ffn": "L8 FFN"}
    for model, color in (("b0", "#12649b"), ("c4", "#bd4823")):
        for role, marker in markers.items():
            row = report["models"][model]["operators"][role]
            ax.scatter(row["flop_per_dram_byte"], row["achieved_tflop_s"], color=color,
                       marker=marker, s=64, label=f"{model.upper()} {names[role]}", zorder=3)
    ax.set(xscale="log", yscale="log", xlabel="Matrix FLOPs per measured DRAM byte",
           ylabel="Matrix throughput (TFLOP/s)", title="RTX 5070 Laptop GPU · operator Roofline")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plot(args.source, args.output)
