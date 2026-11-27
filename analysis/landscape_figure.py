"""Plot three measured loss sections with common axes and color limits."""
import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.language import file_hash


def plot(root):
    surfaces = []
    ids = None
    steps = set()
    for variant in ("b0", "r1", "r2"):
        folder = root / variant
        summary = json.loads((folder / "summary.json").read_text())
        path = folder / "surface.csv"
        if file_hash(path) != summary["surface_sha256"]:
            raise ValueError("surface checksum mismatch")
        if ids is not None and ids != summary["validation_ids"]:
            raise ValueError("different VAL batches")
        ids = summary["validation_ids"]
        steps.add(summary["checkpoint_step"])
        with path.open() as stream:
            values = {(float(r["alpha"]), float(r["beta"])): float(r["validation_batch_ce"])
                      for r in csv.DictReader(stream)}
        grid = np.array([[values[i/100, j/100] for i in range(-10, 11)] for j in range(-10, 11)])
        if len(values) != 441 or grid[10,10] != summary["center_ce"] or not np.isfinite(grid).all():
            raise ValueError("incomplete or inconsistent grid")
        surfaces.append((variant.upper(), summary["center_ce"], grid - summary["center_ce"]))
    if len(steps) != 1:
        raise ValueError("different training steps")
    limit = max(np.abs(surface).max() for _, _, surface in surfaces) or 1.
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.6), constrained_layout=True)
    xy = np.linspace(-0.1, 0.1, 21)
    for ax, (variant, center, surface) in zip(axes, surfaces):
        colors = ax.pcolormesh(xy, xy, surface, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="nearest")
        ax.plot(0, 0, "+", color="black", markersize=6)
        ax.set(title=f"{variant} · center CE {center:.4f}", xlabel="α", ylabel="β", aspect="equal",
               xticks=[-0.1, 0, 0.1], yticks=[-0.1, 0, 0.1])
    fig.colorbar(colors, ax=axes, shrink=0.75, label="CE minus center CE (nats)")
    fig.suptitle(f"Vision loss landscape · step {steps.pop():,} · same {len(ids)} validation images")
    try:
        with TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp) / "landscape.png"
            fig.savefig(staged, dpi=160)
            os.link(staged, root / "landscape.png")
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    plot(parser.parse_args().root)
