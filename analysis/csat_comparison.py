"""Export CSAT subject comparisons from scored, item-level observations."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

from evaluation.csat import SUBJECTS, read_rows, score


def verified_score(path, gold, digest):
    """Recompute metrics and require evidence for every item of the supplied split."""
    if path.is_dir():
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        items = read_rows(path / "items.jsonl")
        predictions = None
    else:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["manifest_sha256"] != digest:
            raise ValueError(f"{path}: score and gold split digests differ")
        summary, items, predictions = result["summary"], result["details"], result.get("predictions")
    if predictions is None:
        predictions = [
            {"id": item["id"], "prediction": item["prediction"],
             "status": "ok" if item["status"] == "invalid_format" else item["status"]}
            for item in items if item["status"] != "missing"
        ]

    expected, rescored = score(gold, predictions)
    by_id = {item["id"]: item for item in items}
    if len(by_id) != len(items) or set(by_id) != {row["id"] for row in gold}:
        raise ValueError(f"{path}: scored item IDs differ from the supplied split")
    fields = ("subject", "answer_type", "points", "accepted_answers", "prediction", "normalized",
              "valid", "missing", "correct", "status")
    for row in rescored:
        stored = by_id[row["id"]]
        if any(stored[field] != row[field] for field in fields):
            raise ValueError(f"{path}: item or answer evidence differs for {row['id']}")
    if any(expected[key] != summary[key] for key in expected):
        raise ValueError(f"{path}: stored summary differs from scores recomputed from items")
    if expected["subject_macro_accuracy_pct"] is None:
        raise ValueError("Comparison requires all three subjects")
    return expected


def comparison_rows(gold_path, runs):
    gold = read_rows(gold_path)
    if len({row["split"] for row in gold}) != 1:
        raise ValueError("Gold file must contain exactly one split")
    digest = hashlib.sha256(gold_path.read_bytes()).hexdigest()
    labels, rows = set(), []
    for spec in runs:
        label, separator, name = spec.partition("=")
        label = label.strip()
        if not separator or not label or not name or label.casefold() in labels:
            raise ValueError(f"Expected a unique nonempty LABEL=PATH: {spec}")
        labels.add(label.casefold())
        summary = verified_score(Path(name), gold, digest)
        row = {"model": label, "split": gold[0]["split"]}
        for subject in SUBJECTS:
            metrics = summary["groups"][subject]
            for key in ("n", "accuracy_pct", "score_pct"):
                row[f"{subject}_{key}"] = metrics[key]
        row["subject_macro_accuracy_pct"] = summary["subject_macro_accuracy_pct"]
        rows.append(row)
    if not rows:
        raise ValueError("At least one scored run is required")
    return rows


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
    width = 0.8 / len(rows)
    names = ["Korean", "Mathematics", "English reading"]
    for axis, metric, title in zip(axes, ("accuracy_pct", "score_pct"),
                                   ("Question accuracy", "Earned exam points")):
        keys = [f"{s}_{metric}" for s in SUBJECTS]
        labels = list(names)
        if metric == "accuracy_pct":
            keys.append("subject_macro_accuracy_pct")
            labels.append("Subject mean")
        for i, row in enumerate(rows):
            positions = [j + (i - (len(rows) - 1) / 2) * width for j in range(len(keys))]
            axis.bar(positions, [row[key] for key in keys], width=width, label=row["model"])
        axis.set_xticks(range(len(keys)), labels)
        axis.set_ylim(0, 100)
        axis.set_ylabel("Percent")
        axis.set_title(title, loc="left")
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=min(3, len(rows)),
                   frameon=False)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True, type=Path, help="Released split JSONL")
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=PATH",
                        help="Student evaluation JSON or scored directory containing items.jsonl and summary.json")
    parser.add_argument("--output", required=True, type=Path, help="New comparison directory")
    parser.add_argument("--plot", action="store_true", help="Also create comparison.png using matplotlib")
    args = parser.parse_args()
    rows = comparison_rows(args.gold, args.run)
    if args.output.exists():
        parser.error("Output directory already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        report = Path(temp) / "report"
        report.mkdir()
        with (report / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        if args.plot:
            plot(rows, report / "comparison.png")
        report.rename(args.output)


if __name__ == "__main__":
    main()
