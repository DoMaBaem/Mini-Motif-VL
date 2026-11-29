"""Collect observed CP-1 validations from closed JSONL records, including checkpoint-resume ancestry."""
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
import time
from zoneinfo import ZoneInfo

from data.language import BUDGETS, FINAL_CHECKPOINT, TRAIN_TARGETS, VALIDATION_INTERVAL, file_hash

CSV_FIELDS = ("target_tokens", "step", "timestamp_utc", "val_task_ce", "val_auxiliary_loss", "ko_val_ce", "en_val_ce")
REPORT_TARGETS = (180_000_000, 190_000_000, 200_000_000)
KST = ZoneInfo("Asia/Seoul")



def stamp(row):
    date = datetime.fromisoformat(row["timestamp_utc"])
    if date.tzinfo is None:
        raise ValueError("ambiguous event timestamp")
    return date


def replace_text(path, text):
    with NamedTemporaryFile("w", dir=path.parent, delete=False, newline="") as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        Path(tmp.name).chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class Journal:
    """Cache sparse records per inode; only parse bytes appended since the last poll."""
    def __init__(self):
        self.files = {}
        self.hashes = {}
        self.launches = {}

    def records(self, path):
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            key = (stat.st_dev, stat.st_ino)
            offset, sparse, train, tail = self.files.get(key, (0, [], None, b""))
            stream.seek(max(0, offset - len(tail)))
            if stat.st_size < offset or stream.read(len(tail)) != tail:
                offset, sparse, train = 0, [], None
            stream.seek(offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                kind = row["event"]
                if kind == "train":
                    train = {k: row[k] for k in ("event", "step", "target_tokens", "timestamp_utc", "train_targets_by_language")}
                elif kind in ("validation", "checkpoint"):
                    if train:
                        sparse.append(train)
                        train = None
                    sparse.append(row)
                offset += len(line)
            stream.seek(max(0, offset - 128))
            self.files[key] = offset, sparse, train, stream.read(min(128, offset))
            return [*sparse, *([train] if train else [])]

    def launch(self, runs, run):
        key = run.resolve()
        if key not in self.launches:
            for log in runs.glob("*/console.log"):
                with log.open("rb") as fp:
                    lines = fp.read(2048).decode(errors="replace").splitlines()
                if (len(lines) >= 4 and lines[2].startswith("command ") and " -m training.language " in lines[2]
                        and Path(lines[3]).name == run.name):
                    self.launches[key] = dict(train_command=lines[2][8:], launch_log=str(log))
                    break
        return self.launches.get(key, dict(train_command=None, launch_log=None))

    def digest(self, path):
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if key not in self.hashes:
            self.hashes[key] = file_hash(path)
        return self.hashes[key]

    def run_events(self, run, *, until=None, seen=None):
        seen = set() if seen is None else seen
        if run.resolve() in seen:
            raise ValueError("cycle in CP-1 ancestry")
        seen.add(run.resolve())
        setup = json.loads((run / "run.json").read_text())
        if setup.get("resume_from"):
            parent = Path(setup["resume_from"])
            parent_setup = json.loads((parent.parent / "run.json").read_text())
            if {k:v for k,v in setup.items() if k != "resume_from"} != {k:v for k,v in parent_setup.items() if k != "resume_from"}:
                raise ValueError("incompatible CP-1 parent")
            yield from self.run_events(parent.parent, until=parent, seen=seen)
        rotated = sorted((p for p in run.glob("metrics.jsonl.*") if p.suffix[1:].isdigit()),
                         key=lambda p: int(p.suffix[1:]), reverse=True)
        for file in [*rotated, run / "metrics.jsonl"]:
            for row in self.records(file):
                yield run, row
                if until and row["event"] == "checkpoint" and row["path"] == until.name:
                    if self.digest(until) != row["sha256"]:
                        raise ValueError("parent checkpoint digest mismatch")
                    return
        if until:
            raise ValueError("resume checkpoint missing from parent log")


def active_run(runs):
    candidates = {}
    parents = set()
    for p in runs.glob("cp1-language-*"):
        if not (p / "metrics.jsonl").is_file() or not (p / "run.json").is_file():
            continue
        state = json.loads((p / "run.json").read_text())
        candidates[p.resolve()] = p
        if state.get("resume_from"):
            parents.add(Path(state["resume_from"]).resolve().parent)
    heads = [p for key,p in candidates.items() if key not in parents]
    if len(heads) != 1:
        raise ValueError(f"expected one CP-1 run lineage; found {heads}")
    return heads[0]


def validation(row, steps):
    targets = row["target_tokens"]
    if (targets < VALIDATION_INTERVAL or targets > TRAIN_TARGETS or targets % VALIDATION_INTERVAL
            or row["step"] * TRAIN_TARGETS != targets * steps):
        raise ValueError("validation does not match the 200M schedule")
    langs = row["by_language"]
    if tuple(langs[k]["targets"] for k in ("ko","en")) != BUDGETS["val"]:
        raise ValueError("incorrect validation language counts")
    ce = row["task_ce"]
    reference = sum(langs[k]["targets"] * langs[k]["ce"] for k in ("ko","en")) / sum(BUDGETS["val"])
    if not (math.isfinite(ce) and math.isclose(ce, reference, rel_tol=1e-9) and math.isfinite(row["auxiliary_loss"])):
        raise ValueError("invalid validation CE or auxiliary loss")
    return dict(target_tokens=targets, step=row["step"], timestamp_utc=row["timestamp_utc"], val_task_ce=ce,
                val_auxiliary_loss=row["auxiliary_loss"], ko_val_ce=langs["ko"]["ce"], en_val_ce=langs["en"]["ce"])


def collect(runs, results, status, journal):
    with (runs / ".cp1-language-milestones.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return register(runs, results, status, journal)


def register(runs, results, status, journal):
    run = active_run(runs)
    setup = json.loads((run / "run.json").read_text())
    if (setup["target_tokens"] != TRAIN_TARGETS or tuple(setup["data"]["budgets"]["train"]) != BUDGETS["train"]
            or tuple(setup["data"]["budgets"]["val"]) != BUDGETS["val"] or setup["validation_interval"] != VALIDATION_INTERVAL):
        raise ValueError("incompatible CP-1 budget")
    vals, reports = {}, {}
    last_train = start = previous = checkpoint = None
    for folder, row in journal.run_events(run):
        if row["event"] == "train":
            last_train = row
        elif row["event"] == "checkpoint":
            if row["step"] == 0:
                start = stamp(row)
            checkpoint = dict(path=str(folder / row["path"]), sha256=row["sha256"], target_tokens=row["target_tokens"])
        else:
            rec = validation(row, setup["steps"])
            n = rec["target_tokens"]
            if n in vals or n != (len(vals) + 1) * VALIDATION_INTERVAL:
                raise ValueError("missing or duplicated validation in canonical log")
            if not last_train or (row["step"],n) != (last_train["step"],last_train["target_tokens"]):
                raise ValueError("validation has no matching completed optimizer update")
            train_counts = last_train["train_targets_by_language"]
            if train_counts != {lang: count * n // TRAIN_TARGETS for lang, count in zip(("ko", "en"), BUDGETS["train"])}:
                raise ValueError("validation cursor has incorrect cumulative training language counts")
            vals[n] = rec
            end = stamp(row)
            if start is None or end < (previous or start):
                raise ValueError("missing CP-0 or invalid validation clock")
            dt = (end - (previous or start)).total_seconds()
            if dt <= 0:
                raise ValueError("nonpositive validation-to-validation time")
            if n in REPORT_TARGETS:
                reports[n] = dict(**rec, val_targets_by_language=dict(zip(("ko","en"),BUDGETS["val"])),
                                  wall_seconds_since_cp0=(end-start).total_seconds(), interval_wall_seconds=dt,
                                  interval_targets_per_wall_second=VALIDATION_INTERVAL/dt, last_logged_checkpoint=checkpoint,
                                  code_commit=setup["code"]["commit"], metrics_path=str(folder / "metrics.jsonl"),
                                  train_targets_by_language=train_counts, **journal.launch(runs, folder))
            previous = end
    complete = False
    if TRAIN_TARGETS in reports:
        final_summary = run / "summary.json"
        if checkpoint and checkpoint["target_tokens"] == TRAIN_TARGETS and final_summary.is_file():
            end = json.loads(final_summary.read_text())
            if (end["checkpoint"] != FINAL_CHECKPOINT or Path(checkpoint["path"]).name != FINAL_CHECKPOINT
                    or end["steps"] != setup["steps"] or end["target_tokens"] != TRAIN_TARGETS
                    or end["train_targets_by_language"] != dict(zip(("ko","en"),BUDGETS["train"]))
                    or journal.digest(Path(checkpoint["path"])) != checkpoint["sha256"]):
                raise ValueError("terminal CP-1 summary or checkpoint mismatch")
            reports[TRAIN_TARGETS]["last_logged_checkpoint"] = checkpoint
            complete = True
        else:
            # Final validation and checkpoint publication are separate trainer transactions.
            reports.pop(TRAIN_TARGETS)
            vals.pop(TRAIN_TARGETS)
    results.mkdir(parents=True, exist_ok=True)
    csv_path = results / "language-validation-200m.csv"
    if csv_path.exists():
        with csv_path.open(newline="") as src:
            reader = csv.DictReader(src)
            if tuple(reader.fieldnames or ()) != CSV_FIELDS:
                raise ValueError("existing validation CSV has a different schema")
            existing = list(reader)
    else:
        existing = []
    replay = []
    old_rows = []
    for index,r in enumerate(existing, 1):
        n = int(r["target_tokens"])
        if n != index * VALIDATION_INTERVAL:
            raise ValueError("existing CSV validation sequence is inconsistent")
        if n in vals and r == {k:str(v) for k,v in vals[n].items()}:
            continue
        old_rows.append(r)
    if old_rows:
        # After a real restart from an earlier checkpoint, keep superseded observations
        # with their original evidence. A changed CSV with no such ancestry is corruption.
        ancestors = {}
        parent = setup.get("resume_from")
        while parent:
            folder = Path(parent).parent
            for origin, row in journal.run_events(folder):
                if row["event"] == "validation":
                    original = validation(row, setup["steps"])
                    ancestors[tuple(str(original[k]) for k in CSV_FIELDS)] = str(origin / "metrics.jsonl")
            parent = json.loads((folder / "run.json").read_text()).get("resume_from")
        for rec in old_rows:
            matched = ancestors.get(tuple(rec[k] for k in CSV_FIELDS))
            if not matched:
                raise ValueError(f"existing validation CSV disagrees with canonical log at {rec['target_tokens']}")
            replay.append(dict(csv_row=rec, original_metrics_path=matched))
        old_evidence = results / "language-milestones-180-200m.json"
        history = dict(resume_from=setup["resume_from"], superseded=replay,
                       previous_milestones=json.loads(old_evidence.read_text()) if old_evidence.is_file() else None)
        frozen = json.dumps(history, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        archive = results / "language-validation-history" / (hashlib.sha256(frozen.encode()).hexdigest() + ".json")
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            replace_text(archive, frozen)
    if len(vals) != len(existing) or replay:
        buf = StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(vals.values())
        replace_text(csv_path, buf.getvalue())
    if reports or replay:
        path = results / "language-milestones-180-200m.json"
        evidence = dict(scope="Observed CP-1 regular validation and elapsed wall time from the logged CP-0 checkpoint",
                        milestones=list(reports.values()))
        text = json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if not path.exists() or path.read_text() != text:
            replace_text(path, text)
        for n,r in reports.items():
            marker = f"<!-- cp1-language-val-{n}-{r['code_commit']}-{r['timestamp_utc']} -->"
            with status.open("a+") as dst:
                fcntl.flock(dst, fcntl.LOCK_EX)
                dst.seek(0)
                if marker in dst.read():
                    continue
                local = stamp(r).astimezone(KST).strftime("%Y-%m-%d %H:%M KST")
                cp = r["last_logged_checkpoint"]
                command = f"명령 `{r['train_command']}`" if r["train_command"] else "실행 명령은 콘솔 기록 확인 필요"
                dst.write(f"\n## {local} — Decoder {n // 1_000_000}M 정기 VAL\n\n"
                          f"- Step {r['step']:,}, 고정 VAL 한국어 350,000 / 영어 150,000 targets. "
                          f"Task CE {r['val_task_ce']:.6f}, 한국어 {r['ko_val_ce']:.6f}, 영어 {r['en_val_ce']:.6f}, "
                          f"auxiliary loss {r['val_auxiliary_loss']:.8f}.\n"
                          f"- CP-0 기록부터 VAL 종료까지 {r['wall_seconds_since_cp0']/3600:.3f}시간, "
                          f"직전 10M 구간 {r['interval_wall_seconds']/3600:.3f}시간. "
                          f"학습 커밋 `{r['code_commit']}`, {command}. "
                          f"로그 `{r['metrics_path']}`, 마지막 저장 `{cp['path']}` (SHA-256 `{cp['sha256']}`). "
                          f"[누적 검증표](results/language-validation-200m.csv) · "
                          f"[실측 근거](results/language-milestones-180-200m.json)\n\n{marker}\n")
                dst.flush()
                os.fsync(dst.fileno())
    progress = dict(run=str(run), latest_train=last_train, latest_published_validation=max(vals,default=0), completed=complete)
    if previous and len(vals) >= 4:
        times = [stamp(r) for r in list(vals.values())[-4:]]
        pace = median([b-a for a,b in zip(times,times[1:])])
        eta = times[-1] + pace * ((TRAIN_TARGETS - max(vals)) // VALIDATION_INTERVAL)
        progress.update(last_three_intervals_median_seconds=pace.total_seconds(), estimated_final_val_kst=eta.astimezone(KST).isoformat())
    return progress


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--status", type=Path, default=Path("EXPERIMENT_STATUS.md"))
    p.add_argument("--watch", type=float, metavar="SECONDS", help="poll until the final checkpoint is verified")
    args = p.parse_args()
    if args.watch is not None and args.watch < 1:
        p.error("--watch must be at least one second")
    journal = Journal()
    prior = None
    while True:
        state = collect(args.runs, args.results, args.status, journal)
        key = state["latest_published_validation"], state["completed"]
        if key != prior:
            print(json.dumps(state, ensure_ascii=False), flush=True)
            prior = key
        if state["completed"] or args.watch is None:
            return
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
