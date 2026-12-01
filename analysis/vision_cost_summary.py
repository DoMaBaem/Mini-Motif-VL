"""Summarize training and resident-input inference costs from completed Vision runs."""
import argparse
import csv
import json
from pathlib import Path


def summarize(source, output):
    with (source / "curves/all-summary.csv").open() as stream:
        candidates = list(csv.DictReader(stream))
    rows = []
    for candidate in candidates:
        variant = candidate["variant"]
        report = json.loads((source / f"{variant}.json").read_text())
        profile = report["forward_profile"]
        training = report["summary"]
        expected = (False, 18750, 16, 224, 20, 100)
        observed = (report["pilot"], training["step"], profile["batch"], profile["resolution"],
                    profile["warmup"], profile["repeats"])
        if observed != expected or len(profile["ms"]) != profile["repeats"]:
            raise ValueError(f"{variant}: unexpected run or forward profile")
        if report["final_validation"]["ce"] != float(candidate["val_ce"]):
            raise ValueError(f"{variant}: final validation differs from the summary")
        rows.append({
            "model": variant, "checkpoint_step": training["step"], "parameters": training["parameters"],
            "val_top1_pct": 100 * report["final_validation"]["top1"],
            "forward_ms_median": profile["latency_ms_median"], "forward_ms_p95": profile["latency_ms_p95"],
            "forward_images_per_second": profile["images_per_second"],
            "forward_allocated_gib": profile["allocated_peak_bytes"] / 2**30,
            "forward_reserved_gib": profile["reserved_peak_bytes"] / 2**30,
            "training_wall_hours": training["total_training_wall_hours"],
            "training_allocated_gib": training["peak_allocated_bytes"] / 2**30,
            "training_reserved_gib": training["peak_reserved_bytes"] / 2**30,
            "source": f"{source}/{variant}.json",
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/vision-full-20261128"))
    parser.add_argument("--output", type=Path, default=Path("results/analysis-followup-20261202/vision-costs.csv"))
    args = parser.parse_args()
    summarize(args.source, args.output)
