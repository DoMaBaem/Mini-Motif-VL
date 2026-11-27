"""Export CP-1 train and validation CE against observed targets across checkpoint resumes."""
import argparse
import csv
import json
from pathlib import Path

from data.language import file_hash


def events(run, visited=None, through=None):
    visited = set() if visited is None else visited
    run = run.resolve()
    if run in visited:
        raise ValueError("cycle in checkpoint history")
    visited.add(run)
    metadata = json.loads((run / "run.json").read_text())
    resume = metadata.pop("resume_from")
    if resume:
        parent = Path(resume)
        parent_metadata = json.loads((parent.parent / "run.json").read_text())
        parent_metadata.pop("resume_from")
        if parent_metadata != metadata:
            raise ValueError("incompatible parent run")
        yield from events(parent.parent, visited, parent)
    with (run / "metrics.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            yield row
            if through and row["event"] == "checkpoint" and row["path"] == through.name:
                if file_hash(through) != row["sha256"]:
                    raise ValueError("resume checkpoint checksum mismatch")
                return
    if through:
        raise ValueError("resume checkpoint missing from parent log")


def export(run, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    measurements = []
    previous_step = targets = 0
    for row in events(run):
        kind = row["event"]
        if kind == "train":
            previous_step += 1
            targets += row["step_targets"]
        if row["step"] != previous_step or row["target_tokens"] != targets:
            raise ValueError("discontinuous training history")
        measurements.append(dict(event=kind, step=previous_step, target_tokens=targets,
                                 ce=row.get("ce"), cumulative_train_ce=row.get("cumulative_ce"),
                                 lr=row.get("lr"), checkpoint=row.get("path"), sha256=row.get("sha256")))
    if not previous_step:
        raise ValueError("no optimizer updates found")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "loss.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=measurements[0].keys())
        writer.writeheader()
        writer.writerows(measurements)
    fig, ax = plt.subplots()
    for kind, style in (("train", "-"), ("validation", "o-")):
        rows = [r for r in measurements if r["event"] == kind]
        if rows:
            ax.plot([r["target_tokens"] / 1e6 for r in rows], [r["ce"] for r in rows], style,
                    linewidth=0.8, label=kind)
    ax.set(xlabel="Cumulative next-token targets (millions)", ylabel="Cross-entropy (nats)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "loss.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.run, args.output)
