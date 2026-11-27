"""Measure architecture sizes from instantiated models, independent of checkpoints."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.decoder import Decoder
from models.vision import VisionClassifier
from models.vlm import Connector
from training.config import VISION_VARIANTS


def count(module):
    return sum(p.numel() for p in module.parameters())


def measure(output):
    output.mkdir(parents=True,exist_ok=False)
    rows = []
    for variant,config in VISION_VARIANTS.items():
        classifier = VisionClassifier(config,42,False)
        rows.append((variant.upper(),count(classifier),count(classifier)))
    lang = Decoder()
    inactive = sum(6 * count(block.ffn.experts[0]) for block in lang.blocks[1:])
    connector = count(Connector())
    full = count(lang) + rows[0][1] - count(classifier.head) + connector
    rows.extend([("Decoder",count(lang),count(lang)-inactive),("Connector",connector,connector),
                 ("B0 VLM",full,full-inactive)])
    with (output / "parameters.csv").open("w") as stream:
        writer=csv.writer(stream)
        writer.writerow(["architecture","unique_parameters","structurally_active_per_token"])
        writer.writerows(rows)
    fig,ax=plt.subplots(figsize=(8,3.8),layout="constrained")
    bars=ax.bar([r[0] for r in rows[:7]],[r[1]/1e6 for r in rows[:7]],color="#285577")
    ax.bar_label(bars,fmt="%.2f",padding=3)
    ax.set(ylabel="Parameters (millions)",title="Vision classifiers at initialization",ylim=(0,20))
    fig.savefig(output/"vision-parameters.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    measure(p.parse_args().output)
