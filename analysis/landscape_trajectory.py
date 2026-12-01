"""Compare the 18 measured ImageNet-100 loss sections on common coordinates and color scale."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = ("b0", "r1", "r2")
PROGRESS = (0, 10, 25, 50, 75, 100)
XY = np.arange(-10, 11) / 100
METHOD = "Conv2d and Linear weights scaled per output filter; other parameters fixed"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_checkpoint(path, summary):
    import torch
    from models.vision import VisionClassifier
    from training.candidates import from_checkpoint

    if digest(path) != summary["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum differs: {path}")
    checkpoint = torch.load(path, mmap=True, weights_only=False, map_location="cpu")
    source = checkpoint["provenance"]
    if (checkpoint["step"] != summary["checkpoint_step"] or source["dataset"] != summary["data"]
            or source["config_sha256"] != summary["config_sha256"]
            or source["runtime"]["selected_backend"] != summary["backend"]):
        raise ValueError(f"Checkpoint metadata differs: {path}")
    with torch.device("meta"):
        model = VisionClassifier(from_checkpoint(source["config"]["model"]), 42, False)
    layout = {}
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            shape = tuple(module.weight.shape)
            if checkpoint["model"][f"{name}.weight"].shape != shape:
                raise ValueError(f"Perturbed filter shape differs: {name}")
            layout[name] = shape
    return layout


def read_surface(path, expected_hash, center):
    if digest(path) != expected_hash:
        raise ValueError(f"Surface checksum differs: {path}")
    with path.open() as source:
        rows = list(csv.DictReader(source))
    points = {(float(r["alpha"]), float(r["beta"])): float(r["validation_batch_ce"]) for r in rows}
    if len(rows) != 441 or set(points) != {(a,b) for a in XY for b in XY}:
        raise ValueError(f"Invalid perturbation grid: {path}")
    # Image columns show alpha (u), rows show beta (v).
    grid = np.array([[points[a,b] for a in XY] for b in XY])
    if not np.isfinite(grid).all() or grid[10,10] != center:
        raise ValueError(f"Invalid CE or mismatched unperturbed center: {path}")
    return grid - center


def collect(root, val_ids, verify_weights):
    ids = val_ids.read_text().splitlines()[:16]
    if len(set(ids)) != 16:
        raise ValueError("Expected 16 distinct VAL image IDs")
    ids_digest = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    grids, rows, layouts = {}, [], {}
    common_data = None
    boundary = np.zeros((21,21), dtype=bool)
    boundary[[0,-1],:] = boundary[:,[0,-1]] = True
    for model in MODELS:
        run = json.loads((root / f"{model}.json").read_text())
        for pct in PROGRESS:
            step = math.ceil(run["final_validation"]["step"] * pct / 100)
            folder = root / "diagnostics" / f"landscape-{pct:03}pct" / model
            summary = json.loads((folder / "summary.json").read_text())
            path = Path(summary["checkpoint"])
            expected = Path(run["checkpoint"]) if pct == 100 else Path(run["run"]) / (
                "cp-0.pt" if pct == 0 else f"step-{step:06}.pt")
            if common_data is None:
                common_data = summary["data"]
            if (summary["checkpoint_step"] != step or path != expected or summary["method"] != METHOD
                    or summary["seed"] != 42 or summary["points"] != 441 or summary["validation_ids"] != ids
                    or summary["data"] != common_data or summary["config_sha256"] != run["config_sha256"]
                    or summary["backend"] != "FLASH_ATTENTION" or summary["dtype"] != "BF16 forward, FP32 cross-entropy"
                    or run["split_hashes"] != summary["data"]["sha256"]
                    or (pct == 100 and run["checkpoint_sha256"] != summary["checkpoint_sha256"])):
                raise ValueError(f"Landscape metadata differs: {folder}")
            if verify_weights:
                layout = verify_checkpoint(path, summary)
                if layouts.setdefault(model, layout) != layout:
                    raise ValueError(f"Perturbed layers changed within {model}")
            center = summary["center_ce"]
            grid = read_surface(folder / "surface.csv", summary["surface_sha256"], center)
            grids[model, pct] = grid
            rows.append(dict(model=model.upper(), training_pct=pct, optimizer_step=step,
                             center_ce=center, min_delta_ce=grid.min(), max_delta_ce=grid.max(),
                             peak_to_peak_ce=grid.max()-grid.min(), mean_boundary_delta_ce=grid[boundary].mean(),
                             grid_points=grid.size, boundary_points=boundary.sum(),
                             val16_ids_sha256=ids_digest, checkpoint_sha256=summary["checkpoint_sha256"],
                             surface_sha256=summary["surface_sha256"]))
    if verify_weights:
        if layouts["r1"] != layouts["r2"] or not layouts["b0"].items() <= layouts["r1"].items():
            raise ValueError("Expected shared projection names and shapes")
        print("Conv2d/Linear named weight shapes:", {k:len(layouts[k]) for k in MODELS})
    return grids, rows


def render(grids, rows, output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "landscape-trajectory.csv"
    with path.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    center = {(r["model"].lower(),r["training_pct"]):r["center_ce"] for r in rows}
    fig,axes = plt.subplots(3,6,figsize=(11.2,5.5))
    fig.subplots_adjust(left=.08,right=.90,bottom=.14,top=.83,wspace=.20,hspace=.50)
    extent = max(abs(g).max() for g in grids.values())
    for i,model in enumerate(MODELS):
        for j,pct in enumerate(PROGRESS):
            ax = axes[i,j]
            image = ax.pcolormesh(XY,XY,grids[model,pct],shading="nearest",vmin=-extent,vmax=extent,cmap="RdBu_r")
            ax.plot(0,0,"+",ms=4,mew=.8,color="#272727")
            ax.set_aspect("equal")
            ax.set(xticks=[-.1,0,.1],yticks=[-.1,0,.1])
            ax.tick_params(labelsize=7,length=2,pad=1,labelleft=j==0,labelbottom=i==2)
            ax.set_title(f"CE {center[model,pct]:.3f}",fontsize=9,pad=3)
            if i==0:
                ax.text(.5,1.32,f"{pct}%",ha="center",fontsize=11,fontweight="bold",transform=ax.transAxes)
            if j==0:
                ax.set_ylabel(f"{model.upper()}    β",fontsize=11)
    barfig=fig.add_axes([.917,.22,.014,.48])
    fig.colorbar(image,cax=barfig)
    barfig.set_title("ΔCE\n(nats)",fontsize=9)
    fig.suptitle("Local validation loss throughout Vision pretraining",fontsize=15,fontweight="semibold",y=.98)
    fig.text(.49,.041,"Color shows CE relative to each center. Axes α and β are filter-normalized perturbation coefficients.",
             ha="center",fontsize=9)
    fig.savefig(output/"landscape-trajectory.png",dpi=180)
    fig.savefig(output/"landscape-trajectory.pdf",metadata={"CreationDate": None,"ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results/vision-full-20261128"))
    parser.add_argument("--val-ids",type=Path,default=Path("results/representation-pilot-20261128/val-ids.txt"))
    parser.add_argument("--output",type=Path,default=Path("results/analysis-followup-20261202"))
    parser.add_argument("--verify-checkpoints",action="store_true",help="Hash and inspect all 18 local checkpoints")
    args = parser.parse_args()
    render(*collect(args.results,args.val_ids,args.verify_checkpoints),args.output)
