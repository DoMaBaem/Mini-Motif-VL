"""Measure attention and FFN residual mapping sites on the original Vision VAL images."""
import argparse
import csv
import json
import math
import platform
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader, Subset

from data.imagenet100 import VisionSplit
from data.language import file_hash
from models.vision import VisionClassifier
from training.candidates import from_checkpoint


def outlier_totals(x, eps):
    """One row per stream (or common D-vector), columns: elements, sum of squares, outliers."""
    x = x.float()
    if x.ndim == 3:
        x = x.unsqueeze(2)
    square = x.square()
    over = x.abs() > 6 * (square.mean(dim=-1, keepdim=True) + eps).sqrt()
    ss = square.sum(dim=(0, 1, 3), dtype=torch.float64)
    return torch.stack((torch.full_like(ss, x.size(0)*x.size(1)*x.size(3)), ss,
                        over.sum(dim=(0, 1, 3))), dim=-1)


def observe_block(block, collect, stack):
    # The FFN residual input is exactly the attention post-mapping result.
    def before(_module, args):
        collect("attention_input", args[0])
    def after_attn(_module, args):
        collect("attention_post_ffn_input", args[0])
    def after_ffn(_module, _args, output):
        collect("ffn_post", output)
    stack.callback(block.register_forward_pre_hook(before).remove)
    stack.callback(block.register_forward_hook(after_ffn).remove)
    if block.uses_streams:
        stack.callback(block.ffn_map.register_forward_pre_hook(after_attn).remove)
        for site, mapper in (("attention_pre_reduced", block.attn_map), ("ffn_pre_reduced", block.ffn_map)):
            def reduced(_module, _args, output, site=site):
                collect(site, output[0])
            stack.callback(mapper.register_forward_hook(reduced).remove)
    else:
        stack.callback(block.ffn_norm.register_forward_pre_hook(after_attn).remove)


@torch.inference_mode()
def measure(checkpoint, expected, loader, device, backend):
    if file_hash(checkpoint) != expected["checkpoint_sha256"]:
        raise ValueError(f"checkpoint digest changed: {checkpoint}")
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    config = from_checkpoint(saved["provenance"]["config"]["model"])
    if (saved["step"] != expected["step"] or saved["provenance"]["dataset"]["sha256"]["val"] != expected["val_sha256"]
            or saved["provenance"]["code"]["commit"] != expected["checkpoint_code"]):
        raise ValueError("checkpoint differs from the previously measured representation")
    model = VisionClassifier(config, 42, False)
    model.encoder.post_multiplier = saved["post_multiplier"]
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    sums = {}
    with ExitStack() as stack, torch.autocast(device.type, dtype=torch.bfloat16), sdpa_kernel(backend):
        for layer, block in enumerate(model.encoder.blocks, 1):
            def collect(site, tensor, layer=layer):
                totals = outlier_totals(tensor, config.norm_eps)
                if tensor.ndim == 4:
                    common = outlier_totals(tensor.float().mean(dim=2), config.norm_eps)
                    totals = torch.cat((common, totals))
                key = (layer, site)
                if key in sums:
                    sums[key] += totals
                else:
                    sums[key] = totals
            observe_block(block, collect, stack)
        for images, _ in loader:
            model(images.to(device))
    rows = []
    for (layer, site), totals in sorted(sums.items()):
        for j, (n, ss, outliers) in enumerate(totals.tolist()):
            if n != expected["image_count"] * config.patch_tokens * config.dim:
                raise ValueError("incomplete activation sample")
            rows.append(dict(layer=layer, site=site, stream=f"stream{j-1}" if j else "common", elements=int(n),
                             rms=math.sqrt(ss/n), outliers=int(outliers), outlier_fraction=outliers/n))
    return rows


def render(records, folder):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, layout="constrained")
    for col, model in enumerate(("b0", "r1", "r2")):
        for site, style in (("attention_input", "-"), ("attention_pre_reduced", "--"),
                            ("attention_post_ffn_input", "-."), ("ffn_pre_reduced", ":"), ("ffn_post", "-")):
            pts = [r for r in records if r["model"] == model and r["percentage"] == 100 and r["site"] == site
                   and r["stream"] == "common"]
            if not pts:
                continue
            for ax, metric in zip(axes[:, col], ("rms", "outlier_fraction")):
                ax.plot([r["layer"] for r in pts], [r[metric] * (100 if metric == "outlier_fraction" else 1)
                        for r in pts], style, marker="." if site == "ffn_post" else None,
                        label=site.replace("_"," "))
        axes[0, col].set_title(model.upper())
        axes[1, col].set_xlabel("Layer")
    axes[0, 0].set_ylabel("RMS")
    axes[1, 0].set_ylabel("Elements above 6× token RMS (%)")
    axes[1, 1].legend(fontsize="small")
    fig.savefig(folder / "mapping-outliers.png", dpi=150)
    plt.close(fig)


def analyze(representations, data, output, device):
    from scripts.run_vision_diagnostics import PERCENTAGES
    reference = json.loads((representations / "provenance.json").read_text())
    ids_path = representations / "val-ids.txt"
    ids = ids_path.read_text().splitlines()
    if len(set(ids)) != 256 or len(ids) != 256:
        raise ValueError("expected 256 distinct original VAL IDs")
    split = VisionSplit(data, "val", 224)
    lookup = {r["source_id"]: i for i, r in enumerate(split.rows)}
    loader = DataLoader(Subset(split, [lookup[i] for i in ids]), batch_size=4)
    runtime = dict(device=str(device), torch=str(torch.__version__), autocast="bfloat16",
                   sdpa="FLASH_ATTENTION", processor=platform.machine() if device.type == "cpu" else torch.cuda.get_device_name(),
                   backend="PyTorch CPU flash SDPA" if device.type == "cpu" else "CUDA flash SDPA",
                   analysis_sha256=file_hash(Path(__file__)), val_ids_sha256=file_hash(ids_path),
                   val_sha256=split.provenance["sha256"]["val"], image_count=256, threshold=6)
    by_model = {m:[] for m in ("b0", "r1", "r2")}
    for record in reference:
        model = Path(record["checkpoint"]).parent.name.split("-")[0]
        if model in by_model:
            by_model[model].append(record)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for model, points in by_model.items():
        if sorted(p["step"] for p in points) != [math.ceil(18750 * pct/100) for pct in PERCENTAGES]:
            raise ValueError("incomplete source checkpoint history")
        for pct, point in zip(PERCENTAGES, sorted(points, key=lambda p:p["step"])):
            if any(runtime[k] != point[k] for k in ("image_count","val_ids_sha256","val_sha256")):
                raise ValueError("VAL selection differs from previous measurements")
            path = output / f"{model}-{pct:03}.json"
            provenance = dict(runtime=runtime, model=model, percentage=pct, step=point["step"],
                              checkpoint=point["checkpoint"], checkpoint_code=point["checkpoint_code"],
                              checkpoint_sha256=point["checkpoint_sha256"])
            if path.exists():
                result = json.loads(path.read_text())
                if result["provenance"] != provenance:
                    raise ValueError(f"existing diagnostic has different provenance: {path}")
            else:
                observations = measure(Path(point["checkpoint"]), point, loader, device, SDPBackend.FLASH_ATTENTION)
                result = dict(provenance=provenance, observations=observations)
                with TemporaryDirectory(dir=output) as tmp:
                    staged = Path(tmp) / path.name
                    staged.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
                    staged.replace(path)
            rows.extend(dict(model=model, percentage=pct, step=point["step"], **r) for r in result["observations"])
            print(model, pct, point["step"], flush=True)
    with TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        with (tmp/"mapping-outliers.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        render(rows, tmp)
        for name in ("mapping-outliers.csv","mapping-outliers.png"):
            (tmp/name).replace(output/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representations", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data-cache/imagenet100"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = parser.parse_args()
    analyze(args.representations, args.data, args.output, torch.device(args.device))
