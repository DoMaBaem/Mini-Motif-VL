"""Collect CUPTI kernel activity records for the approved B0 and C4 checkpoint operators."""
import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path

import torch

from analysis import kernel_profile
from data.language import file_hash


def collect(output, library):
    from cupti import cupti

    native = ctypes.CDLL(str(library.resolve()))
    records = []
    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    repeats = 100

    def buffer_complete(activities):
        for row in activities:
            if row.kind == kind:
                records.append((row.name, row.start, row.end))

    def observe(functions, saved, backend):
        measurements = {}
        for role, run in functions.items():
            for _ in range(20):
                run()
            torch.cuda.synchronize()
            cupti.activity_enable(kind)
            try:
                start = cupti.get_timestamp()
                for _ in range(repeats):
                    run()
                torch.cuda.synchronize()
                end = cupti.get_timestamp()
            finally:
                cupti.activity_disable(kind)
                cupti.activity_flush_all(1)
            dropped = ctypes.c_size_t()
            if native.cuptiActivityGetNumDroppedRecords(None, 0, ctypes.byref(dropped)) or dropped.value:
                raise RuntimeError(f"Missing kernel activity records in {role}")
            launches, times = Counter(), Counter()
            for name, t0, t1 in records:
                if not start <= t0 < t1 <= end:
                    raise RuntimeError(f"Kernel timestamp outside synchronized bounds in {role}")
                launches[name] += 1
                times[name] += t1 - t0
            records.clear()
            if not launches or any(n % repeats for n in launches.values()):
                raise RuntimeError(f"Inconsistent per-forward kernel counts in {role}: {launches}")
            total = sum(times.values())
            measurements[role] = {
                "kernel_launches_per_forward": sum(launches.values()) // repeats,
                "summed_kernel_us_per_forward": total / (1000 * repeats),
                "dropped_records": dropped.value,
                "kernels": [{"symbol": name, "launches": launches[name], "gpu_time_ns": n,
                             "gpu_time_share_pct": 100 * n / total}
                            for name, n in times.most_common()]}
        return dict(checkpoint_step=saved["step"], sdpa_backend=backend.name, operators=measurements)

    cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), buffer_complete)
    report = dict(scope="Per-operator shares of summed GPU kernel durations from CUPTI CONCURRENT_KERNEL records.",
                  timestamp_unit="ns", torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  size=[16, 3, 224, 224], image_rng_seed=42, dtype="BF16 autocast", warmup=20,
                  measured_forwards_per_operator=repeats, libcupti_sha256=file_hash(library),
                  analysis_files={str(p): file_hash(p) for p in (Path('analysis/kernel_activity.py'),
                                                                 Path('analysis/kernel_profile.py'))},
                  models={})
    for name in ("b0", "c4"):
        base = json.loads((output.parent / f"{name}-operator-profile.json").read_text())
        cp = Path(base["checkpoint"])
        if file_hash(cp) != base["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint differs from published {name} profile")
        result = kernel_profile.observe_checkpoint(cp, observe)
        report["models"][name] = dict(checkpoint=str(cp), checkpoint_sha256=base["checkpoint_sha256"], **result)
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--library", required=True, type=Path)
    cli.add_argument("--output", type=Path, default=Path("results/final-evaluation/kernel-activity.json"))
    args = cli.parse_args()
    collect(args.output, args.library)
