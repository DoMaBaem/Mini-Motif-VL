"""Write comparable scores for every completed exam rationale experiment."""
import argparse
import csv
import json
from pathlib import Path


NAMES = {"c4":"Mini-Motif-VL C4","smol":"SmolVLM-256M","varco":"VARCO-VISION-2.0-1.7B","qwen":"Qwen3-VL-2B"}
CONDITIONS = ("original_answer_only","answer_only_same_prompt","answer_and_rationale")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,default=Path("results/csat-rationale-20261207"))
    args=p.parse_args()
    rows=[]
    metrics={}
    for key,name in NAMES.items():
        path=args.directory/("report.json" if key=="qwen" else key+".json")
        if not path.exists():
            continue
        d=json.loads(path.read_text())
        metrics[name]=[]
        conditions = CONDITIONS + (("trained_final",) if "trained_final" in d else ())
        for i,condition in enumerate(conditions):
            r=d[condition]
            s=r if i==0 else r["summary"]
            metrics[name].append(s["subject_macro_accuracy_pct"])
            rows.append(dict(model=name,condition=condition,
                     **{k+"_pct":s["groups"][k]["accuracy_pct"] for k in ("kor","math","eng")},
                     macro_pct=s["subject_macro_accuracy_pct"],correct=s["overall"]["correct"],
                     valid=s["overall"]["valid_answers"],explanation_present=r.get("rationale_count"),
                     correct_with_explanation=r.get("joint"),at_generation_cap=r.get("at_cap"),
                     char_bigram_f1=r.get("mean_char_bigram_f1")))
    with (args.directory/"all-models.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(8.4,4.4),layout="constrained")
    labels=["Answer LoRA / answer prompt","Answer LoRA / paired prompt","Paired LoRA / paired prompt"]
    for i,label in enumerate(labels):
        ax.bar([j+(i-1)*.25 for j in range(len(metrics))],[v[i] for v in metrics.values()],width=.23,label=label)
    ax.set_xticks(range(len(metrics)),list(metrics))
    ax.tick_params(axis="x",labelsize=9)
    ax.set_ylabel("Mean subject accuracy (%)")
    ax.legend(fontsize=8)
    fig.savefig(args.directory/"all-models.png",dpi=180)


if __name__=="__main__":
    main()
