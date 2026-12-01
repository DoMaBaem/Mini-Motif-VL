"""Collect warm-cache DRAM traffic for one forward of each B0 and C4 GPU operator."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from analysis import kernel_profile
from analysis.vision_flops import count
from data.language import file_hash
import torch


RESULTS = Path("results/final-evaluation")
METRICS = ("dram__bytes_op_read.sum", "dram__bytes_op_write.sum")


def summarize(csv_file, launches):
    with csv_file.open() as stream:
        reader = csv.DictReader(line for line in stream if line.startswith('"'))
        units = next(reader)
        if any(units.get(metric) != "byte" for metric in METRICS):
            raise ValueError(f"Missing byte counters in {csv_file}")
        rows = list(reader)
    if len(rows) != launches or len({row["ID"] for row in rows}) != launches:
        raise ValueError(f"Kernel count differs from independent CUPTI trace in {csv_file}")
    kernels = []
    for row in rows:
        read, write = (int(row[m].replace(",", "")) for m in METRICS)
        kernels.append(dict(kernel=row["Kernel Name"], read_bytes=read, write_bytes=write))
    return kernels


def references():
    # The copy reads and writes separate contiguous 128 MiB buffers, larger than the L2 cache.
    src = torch.ones(64 * 1024**2, device="cuda", dtype=torch.bfloat16)
    dst = torch.empty_like(src)
    copy = kernel_profile.elapsed(lambda: dst.copy_(src))
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    out = torch.empty_like(a)
    mm = kernel_profile.elapsed(lambda: torch.mm(a, b, out=out))
    return dict(copy_median_us=copy["median_us"], copy_gb_s=2 * src.nbytes / copy["median_us"] / 1e3,
                bf16_gemm_median_us=mm["median_us"], bf16_gemm_tflop_s=2 * 4096**3 / mm["median_us"] / 1e6)


def collect(ncu, raw, output):
    raw.mkdir(parents=True, exist_ok=True)
    trace = json.loads((RESULTS / "kernel-activity.json").read_text())["models"]
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  ncu=subprocess.check_output([str(ncu), "--version"], text=True).splitlines()[-1],
                  metrics=METRICS, batch=16, warmup=20, measured_forwards_per_operator=1,
                  cache_control="none", clock_control="none", models={})
    for model, evidence in trace.items():
        base = json.loads((RESULTS / f"{model}-operator-profile.json").read_text())
        model_config = json.loads((Path(base["checkpoint"]).parent / "run.json").read_text())["config"]["model"]
        parts = count(model_config)["parts"]
        layers = len(model_config["attention_pattern"])
        n = (model_config["image_size"] // model_config["patch_size"]) ** 2
        dim = model_config["dim"]
        operators = {}
        for role, lane in evidence["operators"].items():
            path = raw / f"{model}-{role}.csv"
            subprocess.run([str(ncu), "--profile-from-start", "off", "--metrics", ",".join(METRICS),
                            "--clock-control", "none", "--cache-control", "none", "--csv", "--page", "raw",
                            "--log-file", str(path), sys.executable, "-m", "analysis.roofline_probe",
                            model, role], check=True)
            kernels = summarize(path, lane["kernel_launches_per_forward"])
            reads = sum(k["read_bytes"] for k in kernels)
            writes = sum(k["write_bytes"] for k in kernels)
            if not reads + writes:
                raise ValueError(f"No DRAM traffic in {model}/{role}")
            us = base["operators"][role]["median_us"]
            row = dict(read_bytes=reads, write_bytes=writes, kernels=kernels, cuda_event_median_us=us)
            # Use the project's matrix-product convention only for comparable attention and FFN scopes.
            if ".attention." in role:
                keys = model_config["window_size"] ** 2 if role.endswith("window") else n
                branches = 1 + int(model_config["attention"] == "differential_v2")
                flops = (parts["qkv_and_output"] + parts["lambda_projection"]) // layers + 4*n*keys*dim*branches
            elif role.endswith(".ffn"):
                flops = parts["ffn_projections"] // layers
            else:
                flops = None
            if flops is not None:
                row.update(matrix_flops=16*flops, flop_per_dram_byte=16*flops/(reads+writes),
                           achieved_tflop_s=16*flops/us/1e6)
            operators[role] = row
        report["models"][model] = dict(checkpoint_sha256=base["checkpoint_sha256"], operators=operators)
    report["references"] = references()
    report["source_sha256"] = {p: file_hash(Path(p)) for p in
                               ("analysis/roofline_probe.py", "analysis/roofline_collect.py")}
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ncu", type=Path, required=True)
    cli.add_argument("--raw", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    collect(args.ncu, args.raw, args.output)
