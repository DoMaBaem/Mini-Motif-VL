"""Plot tokenizer bytes per token and savings against BPE 32K for each language."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def plot(results, output):
    keys = ("bpe32","super32","super64","motif")
    labels = ("BPE 32K","SuperBPE 32K","SuperBPE 64K","Motif-3")
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    positions = np.arange(len(keys))
    for j,(code,lang) in enumerate([("ko","Korean"), ("en","English")]):
        rows = [results[k]["languages"][code] for k in keys]
        if len({(r["manifest_sha256"],r["utf8_bytes"],r["documents"]) for r in rows}) != 1:
            raise ValueError("tokenizers used different held-out documents")
        for ax,metric,mult in zip(axes,("bytes_per_token","saving"),(1,100)):
            ax.bar(positions+(j-.5)*.36,[r[metric]*mult for r in rows],width=.36,label=lang)
    for ax,title in zip(axes,("UTF-8 bytes per token","Token savings vs. BPE 32K (%)")):
        ax.set(ylabel=title,xticks=positions,xticklabels=labels)
        ax.tick_params(axis="x",labelrotation=20)
        ax.axhline(0,color="black",linewidth=.6)
        ax.legend()
    fig.suptitle("Tokenizer comparison · 1,000 held-out documents per language")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--metrics",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    plot(json.loads(args.metrics.read_text()),args.output)
