"""Evaluate real, selected VLM checkpoints and SmolVLM on identical external holdout questions."""
import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from data.imagenet100 import image_hash
from data.language import file_hash
from evaluation.artifacts import finish_external
from evaluation.generation_profile import TIMING_SCOPES, profile, timing_summary
from evaluation.vqa_metrics import REVISION, anls, consensus, dependencies, extract, prompt


def generate(row, root, answer, reference):
    from demo.generate import ContextOverflow

    text, limit = prompt(row)
    result = dict(task=row["task"], id=row["id"], group=row["group"], response=None, failure=None, score=0.0, max_new_tokens=limit)
    with Image.open(root / row["image"]) as image:
        if image_hash(image) != row["image_sha256"]:
            raise ValueError(f"image content changed: {row['task']}/{row['id']}")
        try:
            response, stats = answer(image, text, limit)
        except ContextOverflow as exc:
            result.update(failure="context_overflow", detail=str(exc), processor=exc.stats)
            return result
    result.update(response=response, processor=stats)
    if not response.strip():
        result["failure"] = "empty_answer"
    elif row["task"] == "DocVQA":
        result["score"] = anls(response, row["answers"])
    elif row["task"] == "TextVQA":
        result["score"] = consensus(response, row["answers"], reference[0])
    else:
        label = extract(response, row["options"], *reference[1:])
        result["extracted"] = label
        if label not in row["options"]:
            result["failure"] = "invalid_choice"
        else:
            result["score"] = float(label == row["answer"])
    return result


def summarize(results):
    by_task = defaultdict(list)
    for r in results:
        by_task[r["task"]].append(r)
    metrics = {}
    for name, rows in by_task.items():
        failure = Counter(r["failure"] for r in rows if r["failure"])
        if name == "K-MMBench":
            groups = defaultdict(list)
            for row in rows:
                groups[row["group"]].append(row["score"])
            values = [float(all(hits)) for hits in groups.values()]
            metric = "CircularEval"
        else:
            values = [r["score"] for r in rows]
            metric = "ANLS" if name == "DocVQA" else "VQA_consensus"
        metrics[name] = dict(metric=metric, score=sum(values)/len(values), scoring_denominator=len(values),
                             row_count=len(rows), failure_counts=dict(failure),
                             context_overflow_fraction=failure["context_overflow"]/len(rows))
        timed = [r["processor"] for r in rows if r.get("processor", {}).get("generated_positions", 0) > 0]
        if timed:
            metrics[name]["generation_timing"] = timing_summary(timed)
    return metrics


def score(args):
    import torch
    import transformers
    from demo.generate import Generator
    from evaluation.reference_models import SMOL, SMOL_REVISION
    from evaluation.smolvlm import SmolGenerator

    root = args.data
    meta = json.loads((root / "metadata.json").read_text())
    if file_hash(root / "questions.jsonl") != meta["questions_sha256"]:
        raise ValueError("benchmark image/question manifest changed")
    reference = dependencies(args.references)
    if args.smol:
        source = dict(model=SMOL, revision=SMOL_REVISION, processor=SMOL_REVISION)
    else:
        source = dict(checkpoint=str(args.checkpoint), sha256=file_hash(args.checkpoint), tokenizer=file_hash(args.tokenizer))
    provenance = dict(model=source, benchmark=meta, evaluator=REVISION, torch=str(torch.__version__),
                      transformers=transformers.__version__, gpu=torch.cuda.get_device_name(), shots=0,
                      greedy=True, timing_scopes=TIMING_SCOPES, max_new_tokens={"DocVQA":64, "TextVQA":64, "K-MMBench":8},
                      implementation={name:file_hash(Path(name)) for name in ("evaluation/visual.py","evaluation/vqa_metrics.py",
                            "evaluation/smolvlm.py","evaluation/generation_profile.py","demo/generate.py","data/multimodal.py")})
    if finish_external(args.output, "visual", root / "questions.jsonl", provenance, summarize):
        return
    if args.smol:
        model = SmolGenerator()
        answer = model.answer
    else:
        model = Generator(args.checkpoint, args.tokenizer, "cuda")
        answer = model.answer_with_stats
    args.output.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.output / "responses.sqlite") as db:
        db.execute("create table if not exists metadata (id integer primary key,value text)")
        db.execute("create table if not exists results (task text,id text,value text,primary key(task,id))")
        blob = json.dumps(provenance, sort_keys=True)
        db.execute("insert or ignore into metadata values (1,?)", (blob,))
        if db.execute("select value from metadata where id=1").fetchone()[0] != blob:
            raise ValueError("resume requires the same model, evaluation data, implementation and runtime")
        db.commit()
        db.execute("create table if not exists generation_profile (id integer primary key, value text)")
        prior_profile = db.execute("select value from generation_profile where id=1").fetchone()
        if prior_profile:
            generation_profile = json.loads(prior_profile[0])
        else:
            generation_profile = profile(answer)
            db.execute("insert into generation_profile values (1,?)", (json.dumps(generation_profile, allow_nan=False),))
            db.commit()
        rows = []
        with (root / "questions.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["task"], row["id"])
                old = db.execute("select value from results where task=? and id=?", key).fetchone()
                if old:
                    rows.append(json.loads(old[0]))
                    continue
                outcome = generate(row, root, answer, reference)
                db.execute("insert into results values (?,?,?)", (*key, json.dumps(outcome, ensure_ascii=False)))
                db.commit()
                rows.append(outcome)
                if len(rows) % 50 == 0:
                    print(f"VLM evaluation {len(rows)}/6329", flush=True)
    counts = Counter(x["task"] for x in rows)
    if counts != {"K-MMBench":4329,"DocVQA":1000,"TextVQA":1000}:
        raise ValueError(f"incomplete external evaluation: {counts}")
    if not finish_external(args.output, "visual", root / "questions.jsonl", provenance, summarize):
        raise ValueError("missing committed visual responses")
    print(json.dumps(summarize(rows), indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data","output","references"):
        cli.add_argument("--"+name, type=Path, required=True)
    model = cli.add_mutually_exclusive_group(required=True)
    model.add_argument("--smol", action="store_true")
    model.add_argument("--checkpoint", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    if bool(args.tokenizer) != bool(args.checkpoint):
        cli.error("supply the matching tokenizer with the student checkpoint")
    score(args)
