"""Atomically publish evaluation summaries and verify their per-item SQLite evidence."""
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix="."+path.name+"-", delete=False, mode="w",
                            encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_summary(path):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass  # Old, interrupted non-atomic write. The response DB remains authoritative.
    return None


def finish_external(output, track, manifest, provenance, summarize):
    """Return False for an unfinished DB. Rebuild a missing summary from complete rows."""
    summary = output / "summary.json"
    db_path = output / "responses.sqlite"
    if not db_path.exists():
        if read_summary(summary) is not None:
            raise ValueError(f"evaluation summary has no response database: {summary}")
        return False
    if track == "language":
        table, column, meta = "responses", "result", "setup"
    elif track == "visual":
        table, column, meta = "results", "value", "metadata"
    else:
        raise ValueError(f"unknown evaluation track: {track}")
    with closing(sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
        # An interruption may occur between creation and the first metadata commit.
        if table not in tables or meta not in tables:
            if summary.exists():
                raise ValueError("response database schema is incomplete")
            return False
        setting = db.execute(f"select value from {meta} where id=1").fetchone()
        if setting is None:
            if summary.exists() or db.execute(f"select 1 from {table} limit 1").fetchone():
                raise ValueError("response database is missing provenance")
            return False
        if json.loads(setting[0]) != provenance:
            raise ValueError("incompatible previous evaluation provenance")
        extras = {}
        if track == "visual":
            from evaluation.generation_profile import timing_summary
            if "generation_profile" not in tables:
                return False
            entry = db.execute("select value from generation_profile where id=1").fetchone()
            if entry is None:
                return False
            profile = json.loads(entry[0])
            if (profile["warmup"] != 20 or profile["repeats"] != 100 or len(profile["samples"]) != 100
                    or any(profile.get(k) != v for k,v in timing_summary(profile["samples"]).items())):
                raise ValueError("invalid stored generation profile")
            extras["generation_profile"] = profile
        cached = {}
        for task, key, blob in db.execute(f"select task,id,{column} from {table}"):
            row = json.loads(blob)
            if (row["task"], str(row["id"])) != (task, key):
                raise ValueError("cached response does not match its item key")
            cached[task, key] = row
    with manifest.open() as f:
        expected = [(r["task"], str(r["id"])) for r in map(json.loads, f)
                    if track == "visual" or r["task"].startswith(("KoBEST/", "KMMLU/"))]
    keys = set(expected)
    if len(keys) != len(expected) or cached.keys() - keys:
        raise ValueError("duplicate benchmark ID or unexpected response outside the fixed manifest")
    if cached.keys() != keys:
        return False
    rows = [cached[key] for key in expected]
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                 separators=(",", ":")).encode() + b"\n")
    metrics = summarize(rows)
    evidence = {"row_count": len(rows), "responses_sha256": digest.hexdigest()}
    result = dict(provenance=provenance, metrics=metrics, evidence=evidence, **extras)
    existing = read_summary(summary)
    if existing is not None:
        if existing == result:
            return True
        if existing != {"provenance": provenance, "metrics": metrics}:
            raise ValueError(f"completed summary disagrees with its stored responses: {summary}")
    atomic_json(summary, result)
    return True
