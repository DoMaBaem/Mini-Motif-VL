"""Export layer-wise metrics and figures for measured checkpoints sharing the same VAL IDs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def export(root, output, title):
    checkpoints = []
    for path in sorted(root.glob("*/summary.json")):
        report = json.loads(path.read_text())
        name = Path(report["checkpoint"]).parent.name.split("-")[0].upper()
        checkpoints.append((name, path, report))
    if not checkpoints or len({r["val_ids_sha256"] for _,_,r in checkpoints}) != 1:
        raise ValueError("provide reports from the same fixed VAL sample")
    steps = {r["step"] for _,_,r in checkpoints}
    models = {name for name,_,_ in checkpoints}
    if len(checkpoints) != len(steps) * len(models) or len({(m,r["step"]) for m,_,r in checkpoints}) != len(checkpoints):
        raise ValueError("incomplete or duplicated step/model combinations")
    output.mkdir(parents=True, exist_ok=False)
    (output/"val-ids.txt").write_bytes((checkpoints[0][1].parent/"val-ids.txt").read_bytes())
    layers_table, entropies, weights, provenance = [], [], [], []
    figs, axes = {}, {}
    for name, dims, size in [("spectra",(2,2),(9,7)),("attention",(1,1),(7,4)),("outliers",(1,2),(9,4))]:
        figs[name], ax = plt.subplots(*dims, figsize=size, layout="constrained", squeeze=False)
        axes[name] = ax.ravel()
        figs[name].suptitle(title + f" · step {max(steps)}")
    styles = {"B0":"-","A1":"--","R1":"-.","R2":":"}
    for model, path, report in checkpoints:
        step = report["step"]
        provenance.append({k:report[k] for k in ("step","checkpoint","checkpoint_sha256","checkpoint_code","analysis_sha256",
                                                   "dataset_revision","val_sha256","val_ids_sha256","image_count")})
        layers = report["layers"]
        axis = list(range(1, len(layers) + 1))
        for i, layer in enumerate(layers.values(), 1):
            common = layer["outlier"]["common"]
            layers_table.append(dict(model=model, step=step, layer=i, scope=layer["attention_scope"],
                                     **layer["hidden"], common_rms=common["rms"], outlier_fraction=common["fraction"]))
            for name, entry in layer["attention_entropy"].items():
                entropies.append(dict(model=model,step=step,layer=i,scope=layer["attention_scope"],map=name,
                                      entropy=entry["mean"], valid=sum(entry["valid_queries"]),
                                      undefined=sum(entry["invalid_queries"])))
            for name, entry in layer["weights"].items():
                weights.append(dict(model=model,step=step,layer=i,weight=name,rows=entry["shape"][0],
                                    cols=entry["shape"][1], **{k:v for k,v in entry.items() if k!="shape"}))
        if step != max(steps):
            continue
        style = styles.get(model, "-")
        for ax, values in zip(axes["spectra"][:3], (
            [l["weights"]["attention.q"]["stable_rank"] for l in layers.values()],
            [l["hidden"]["stable_rank"] for l in layers.values()],
            [l["hidden"]["normalized_spectral_entropy"] for l in layers.values()])):
            ax.plot(axis, values, style, label=model)
        with np.load(path.parent/"singular-values.npz", allow_pickle=False) as spectra:
            s = spectra[f"layer{len(layers):02}.hidden_mean_singular_values"]
            axes["spectra"][3].semilogy(np.arange(1, len(s)+1), s, style, label=model)
        if model in ("B0","A1"):
            for kind in next(iter(layers.values()))["attention_entropy"]:
                axes["attention"][0].plot(axis, [l["attention_entropy"][kind]["mean"] for l in layers.values()],
                                          marker=".", label=f"{model} {kind}")
        roles = ("rms","fraction")
        for ax, role in zip(axes["outliers"], roles):
            scale = 100 if role == "fraction" else 1
            ax.plot(axis, [l["outlier"]["common"][role]*scale for l in layers.values()], style, label=model)
    for name, table in [("hidden",layers_table),("attention",entropies),("weights",weights)]:
        with (output/(name+".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    (output/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    labels = {"spectra":["Q projection stable rank","Patch hidden stable rank","Hidden normalized spectral entropy",
                         "Mean singular value (final layer)"],
              "attention":["Entropy / log(valid keys)"], "outliers":["Block output RMS","Elements above 6× token RMS (%)"]}
    for name, group in axes.items():
        for i, ax in enumerate(group):
            ax.set(xlabel="Singular value index" if name=="spectra" and i==3 else "Transformer layer", ylabel=labels[name][i])
            ax.grid(axis="y", alpha=.25)
            ax.legend(fontsize=8)
        figs[name].savefig(output/(name+".png"), dpi=160)
        plt.close(figs[name])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--title", required=True)
    args = cli.parse_args()
    export(args.root, args.output, args.title)
