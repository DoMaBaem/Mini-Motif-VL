"""Plot kernel-duration shares recorded by analysis.kernel_activity."""
import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def family(symbol):
    if "flash_fwd_kernel" in symbol:
        return "Flash attention"
    if "gemm" in symbol.lower():
        return "GEMM"
    if "copy_kernel" in symbol:
        return "Copy / cast"
    if "reduce_kernel" in symbol:
        return "Reduction"
    if "elementwise_kernel" in symbol:
        return "Elementwise"
    return "Other"


def plot(source, dest):
    data = json.loads(source.read_text())
    colors = {"GEMM":"#395f9a", "Flash attention":"#00897b", "Elementwise":"#dd8c40",
              "Copy / cast":"#9471b2", "Reduction":"#8a9f63", "Other":"#aeb8c2"}
    scopes = [("L7.attention.window", "L7 window attention"), ("L8.attention.global","L8 global attention"),
              ("L8.ffn","L8 FFN"), ("residual","Residual update"),
              ("L8.attention_mapping","L8 attention mapping"), ("L8.ffn_mapping","L8 FFN mapping")]
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    ypos, labels = [], []
    for role, title in scopes:
        for model, measured in data["models"].items():
            key = ("residual_add" if model == "b0" else "residual_post_mix") if role == "residual" else role
            if key not in measured["operators"]:
                continue
            group = measured["operators"][key]
            times = Counter()
            for kernel in group["kernels"]:
                times[family(kernel["symbol"])] += kernel["gpu_time_ns"]
            y = len(ypos)
            ypos.append(y)
            labels.append(f"{model.upper()}   {title}")
            start = 0
            for f, color in colors.items():
                width = 100 * times[f] / times.total()
                ax.barh(y,width,left=start,height=.66,color=color)
                start += width
            ax.text(101,y,f"{group['summed_kernel_us_per_forward']:.1f} µs",va="center",fontsize=9)
    ax.set(yticks=ypos,yticklabels=labels,xticks=[0,25,50,75,100],xlim=(0,114))
    ax.invert_yaxis()
    ax.tick_params(axis="both",length=0)
    for side in ("right","left","top"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Share of summed GPU kernel durations within each operator (%)")
    ax.set_title("GPU kernel time by operator and model",loc="left",weight="semibold",pad=10)
    handles = [Patch(color=color,label=f) for f,color in colors.items()]
    fig.legend(handles=handles,loc="outside lower center",ncol=3,frameon=False,fontsize=9)
    fig.savefig(dest,dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("results/final-evaluation/kernel-activity.json"))
    p.add_argument("--output",type=Path,default=Path("results/final-evaluation/kernel-time-shares.png"))
    args=p.parse_args()
    plot(args.input,args.output)
