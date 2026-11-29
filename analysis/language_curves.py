"""Export raw CP-1–5 CE and target-weighted train CE over each regular validation interval."""
import argparse
import csv
import hashlib
import math
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from data.language import file_hash


def compatible(settings):
    setup = dict(settings)
    setup.pop("resume_from", None)
    setup.pop("resume_sha256", None)
    if setup.get("stage") and "code" in setup:
        setup["code"] = {k: v for k, v in setup["code"].items() if k != "commit"}
    return setup


def events(run, visited=None, through=None, resume_sha256=None):
    visited = set() if visited is None else visited
    run = run.resolve()
    if run in visited:
        raise ValueError("cycle in checkpoint history")
    visited.add(run)
    metadata = json.loads((run / "run.json").read_text())
    resume = metadata.get("resume_from")
    if resume:
        parent = Path(resume)
        parent_metadata = json.loads((parent.parent / "run.json").read_text())
        if compatible(parent_metadata) != compatible(metadata):
            raise ValueError("incompatible parent run")
        yield from events(parent.parent, visited, parent, metadata.get("resume_sha256"))
    # A VLM checkpoint rename can succeed before its log stamp is appended.
    # The child binds the validated .pt file by hash. Older VLM runs only logged VAL.
    fallback_step = checkpoint_digest = pending_stamp = None
    if through and "stage" in metadata and (resume_sha256 or "resume_from" not in metadata):
        match = re.fullmatch(r"step-(\d+)\.pt", through.name)
        if not match or not through.is_file():
            raise ValueError("invalid VLM resume checkpoint")
        fallback_step = int(match[1])
        checkpoint_digest = file_hash(through)
        if resume_sha256 and checkpoint_digest != resume_sha256:
            raise ValueError("child resume checkpoint checksum mismatch")
    with (run / "metrics.jsonl").open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if pending_stamp is not None and not stream.read().strip():
                    break
                raise
            if pending_stamp is not None:
                if row["event"] == "checkpoint":
                    if any(row.get(k) != v for k, v in pending_stamp.items()):
                        raise ValueError("resume checkpoint stamp differs from child or validation")
                    yield row
                else:
                    yield pending_stamp
                return
            yield row
            if fallback_step == row["step"] and row["event"] == "validation":
                pending_stamp = dict(event="checkpoint", step=row["step"], target_tokens=row["target_tokens"],
                                     path=through.name, sha256=checkpoint_digest)
            elif through and row["event"] == "checkpoint" and row["path"] == through.name:
                if file_hash(through) != row["sha256"]:
                    raise ValueError("resume checkpoint checksum mismatch")
                return
    if pending_stamp is not None:
        yield pending_stamp
        return
    if through:
        raise ValueError("resume checkpoint missing from parent log")


def measurements(history, through_targets=None):
    raw, intervals = [], []
    previous_step = targets = count = start_step = start_targets = 0
    nll = 0.0
    for row in history:
        kind = row["event"]
        n = None
        if kind == "train":
            previous_step += 1
            n = row["target_tokens"] - targets
            if n <= 0 or row.get("step_targets", n) != n:
                raise ValueError("invalid per-update target count")
            targets += n
            count += n
            nll += row["ce"] * n
        if row["step"] != previous_step or row["target_tokens"] != targets:
            raise ValueError("discontinuous training history")
        raw.append(dict(event=kind, step=previous_step, target_tokens=targets, step_targets=n,
                        ce=row.get("ce"), cumulative_train_ce=row.get("cumulative_ce"),
                        lr=row.get("lr"), checkpoint=row.get("path"), sha256=row.get("sha256")))
        if kind == "validation":
            if not count:
                raise ValueError("no new training targets in validation interval")
            intervals.append(dict(start_step=start_step, end_step=previous_step, start_targets=start_targets,
                                  end_targets=targets, interval_targets=count,
                                  token_weighted_train_ce=nll / count, raw_validation_ce=row["ce"]))
            start_step, start_targets = previous_step, targets
            nll = 0.0
            count = 0
            if targets == through_targets:
                break
    if through_targets is not None and (not intervals or intervals[-1]["end_targets"] != through_targets):
        raise ValueError("requested validation boundary was not recorded")
    if not previous_step:
        raise ValueError("no optimizer updates found")
    return raw, intervals


def ensure_export(run, output, *, through_targets=None, compact=False):
    """Write files in a staging directory, then publish the manifest after all products."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run, output = Path(run), Path(output)
    raw, intervals = measurements(events(run), through_targets)
    setup = json.loads((run / "run.json").read_text())
    if "validation_interval" in setup:
        cadence = setup["validation_interval"]
        expected = list(range(cadence, raw[-1]["target_tokens"] + 1, cadence))
        observed = [r["end_targets"] for r in intervals]
    else:
        expected = sorted({math.ceil(setup["steps"] * i / 20) for i in range(1, 21)} - {0})
        expected = [step for step in expected if step <= raw[-1]["step"]]
        observed = [r["end_step"] for r in intervals]
    if observed != expected:
        raise ValueError("observed validation intervals differ from the training schedule")
    summary = run / "summary.json"
    if summary.is_file() and through_targets is None:
        end = json.loads(summary.read_text())
        if not intervals or (intervals[-1]["end_step"], intervals[-1]["end_targets"]) != (end["steps"], end["target_tokens"]):
            raise ValueError("final validation and completion record differ")
    history_sha256 = hashlib.sha256()
    for record in raw:
        history_sha256.update((json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode())
    source = dict(exporter_sha256=file_hash(Path(__file__)), optimizer_updates=raw[-1]["step"],
                  targets=raw[-1]["target_tokens"], validation_intervals=len(intervals),
                  history_sha256=history_sha256.hexdigest(), run_sha256=file_hash(run / "run.json"),
                  through_validation_targets=through_targets, include_raw_csv=not compact)
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "manifest.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["source"] == source and all((output / name).is_file() and file_hash(output / name) == digest
                                              for name, digest in saved["products"].items()):
            return
    with TemporaryDirectory(dir=output) as folder:
        temp = Path(folder)
        for name, rows in (("loss.csv", raw), ("interval-ce.csv", intervals)):
            if not rows or (compact and name == "loss.csv"):
                continue
            with (temp / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        fig, ax = plt.subplots(layout="constrained")
        train = [r for r in raw if r["event"] == "train"]
        scale, unit = (1_000_000, "millions") if train[-1]["target_tokens"] >= 1_000_000 else (1_000, "thousands")
        ax.plot([r["target_tokens"] / scale for r in train], [r["ce"] for r in train],
                color="#999999", alpha=0.35, linewidth=0.5, label="Train, raw update")
        if intervals:
            x = [r["end_targets"] / scale for r in intervals]
            ax.plot(x, [r["token_weighted_train_ce"] for r in intervals], "o-", markersize=3,
                    label="Train, 5% intervals (target-weighted)")
            ax.plot(x, [r["raw_validation_ce"] for r in intervals], "s-", markersize=3, label="Validation, raw")
        ax.set(xlabel=f"Cumulative supervised target tokens ({unit})", ylabel="Task cross-entropy (nats)")
        ax.legend()
        fig.savefig(temp / "loss.png", dpi=160)
        plt.close(fig)
        products = {p.name: file_hash(p) for p in sorted(temp.iterdir())}
        for name in products:
            (temp / name).replace(output / name)
        (temp / "manifest.json").write_text(json.dumps(dict(source=source, products=products), indent=2) + "\n")
        (temp / "manifest.json").replace(marker)


# Historical analysis entry point for the full raw and interval export.
export = ensure_export


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--through-validation-targets", type=int,
                        help="stop at the specified exact validation, also for active runs")
    parser.add_argument("--compact", action="store_true", help="omit the per-event CSV while retaining raw train CE on the plot")
    args = parser.parse_args()
    ensure_export(args.run, args.output, through_targets=args.through_validation_targets, compact=args.compact)
