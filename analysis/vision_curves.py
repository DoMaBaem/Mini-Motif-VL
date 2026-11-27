"""Render measured CE against training exposures and tabulate Tokens@Loss."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def timeline(run, stop=None, active=None):
    active=set() if active is None else active
    absolute=run.resolve()
    if absolute in active:
        raise ValueError("cyclic resume history")
    active.add(absolute)
    setup=json.loads((run/"run.json").read_text())
    events=[json.loads(line) for line in (run/"metrics.jsonl").read_text().splitlines()]
    if stop is not None:
        events=[e for e in events if e["step"]<=stop]
    if setup.get("resume_from"):
        ckpt=Path(setup["resume_from"])
        if not ckpt.is_absolute():
            ckpt=run.parent.parent/ckpt
        old=json.loads((ckpt.parent/"run.json").read_text())
        if any(old[key]!=setup[key] for key in ("code","dataset","config","config_sha256","runtime")):
            raise ValueError("different provenance in resume history")
        start=next(e["step"] for e in events if e["event"]=="train")
        events=timeline(ckpt.parent,start-1,active)+events
    return events


def tokens_at_loss(validations, goal):
    previous=None
    for row in validations:
        if row["scheduled"]:
            if row["ce"]<=goal:
                if previous is not None:
                    return previous["patch_tokens"]
                previous=row
            else:
                previous=None
    return None


def chart(runs, output, thresholds):
    if not runs or len(set(runs))!=len(runs):
        raise ValueError("supply distinct run paths")
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(8,7),layout="constrained")
    rows=[]
    points=[]
    reference=None
    pilots=set()
    for run in runs:
        setup=json.loads((run/"run.json").read_text())
        summary=json.loads((run/"summary.json").read_text())
        pilots.add(setup["pilot"])
        facts=(setup["dataset"],setup["config"]["training"],setup["config"]["seed"],setup["limit"])
        if reference is None:
            reference=facts
        elif reference!=facts or len(pilots)>1:
            raise ValueError("runs must use the same data, training budget and phase")
        logs=timeline(run)
        train=[e for e in logs if e["event"]=="train"]
        val=[e for e in logs if e["event"]=="validation"]
        if [t["step"] for t in train]!=list(range(1,setup["limit"]+1)) or not val:
            raise ValueError("missing or duplicated training steps")
        scheduled={math.ceil(setup["full_steps"]*0.05*i) for i in range(1,21)}
        expected={step for step in scheduled if step<=setup["limit"]}
        if {r["step"] for r in val if r["scheduled"]}!=expected or val[-1]["step"]!=setup["limit"]:
            raise ValueError("missing scheduled/final validation")
        variant=run.name.split("-pilot-")[0] if setup["pilot"] else run.name.split("-full-")[0]
        points.extend({"variant": variant, "phase": "pilot" if setup["pilot"] else "full",
                       "step": e["step"], "split": e["split"], "patch_tokens": e["patch_tokens"],
                       "ce": e["ce"], "val_top1": e.get("top1", "")} for e in logs)
        # Raw per-step observations are retained in ce-by-step.csv.
        window = 100 if len(runs) > 1 and not setup["pilot"] else 1
        batches = [train[i:i+window] for i in range(0, len(train), window)]
        line,=axes[0].plot([batch[-1]["patch_tokens"]/1e6 for batch in batches],
                           [sum(r["ce"] for r in batch)/len(batch) for batch in batches],
                           label=variant.upper(),alpha=0.85,lw=1)
        axes[1].plot([r["patch_tokens"]/1e6 for r in val],[r["ce"] for r in val],
                     label=variant.upper(),color=line.get_color(),marker="o",ms=4)
        row=dict(variant=variant,run=run.name,phase="pilot" if setup["pilot"] else "full",
                 steps=train[-1]["step"],patch_tokens=train[-1]["patch_tokens"],val_ce=val[-1]["ce"],
                 val_top1=val[-1]["top1"],train_ce_mean=sum(t["ce"] for t in train)/len(train),
                 train_wall_hours=summary["total_training_wall_hours"],peak_allocated_gib=summary["peak_allocated_bytes"]/1024**3)
        for i,threshold in enumerate(thresholds,1):
            row[f"threshold_{i}"]=threshold
            row[f"patch_tokens_at_L{i}"]=tokens_at_loss(val,threshold)
        rows.append(row)
    if thresholds:
        if pilots=={True}:
            raise ValueError("Tokens@Loss is defined for scheduled full-run validations")
        baseline=next((r for r in rows if r["variant"]=="b0"),None)
        for row in rows:
            for i in (1,2):
                value=row[f"patch_tokens_at_L{i}"]
                ref=baseline[f"patch_tokens_at_L{i}"] if baseline else None
                row[f"saving_L{i}"]=1-value/ref if ref and value is not None else None
    axes[0].set_ylabel("Train CE (raw)" if window == 1 else f"Train CE ({window}-step mean)")
    axes[1].set(xlabel="Cumulative patch tokens (millions)",ylabel="Validation CE")
    for ax in axes:
        ax.grid(axis="y",alpha=0.2)
        ax.legend()
    fig.suptitle("Vision diagnostic pilot" if pilots=={True} else "Vision pretraining")
    output.mkdir(parents=True,exist_ok=False)
    fig.savefig(output/"vision-ce.png",dpi=180)
    plt.close(fig)
    for filename, records in [("vision-results.csv", rows), ("ce-by-step.csv", points)]:
        with (output / filename).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs="+",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--thresholds",nargs=2,type=float,default=())
    args=cli.parse_args()
    chart(args.runs,args.output,args.thresholds)
