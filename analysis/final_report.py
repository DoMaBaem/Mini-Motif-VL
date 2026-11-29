"""Consolidate §§3.6.1–5 from completed, checkpoint-bound evaluations."""
import argparse
import csv
import hashlib
import inspect
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.language_curves import events
from analysis.vision_flops import count
from data.language import BUDGETS, file_hash
from data.multimodal import QUOTAS
from evaluation.reference_models import SMOL, SMOL_REVISION

STAGES = {"joint": "CP-3 Joint", "sft": "CP-4 SFT", "extra_sft": "CP-5-SFT", "kd": "CP-5-KD"}
VISUAL = {"TextVQA": "VQA_consensus", "DocVQA": "ANLS", "K-MMBench": "CircularEval"}
GIB = 2 ** 30


def require(condition, description):
    if not condition:
        raise ValueError(description)


def unit(value):
    require(isinstance(value, (int, float)) and 0 <= value <= 1, "invalid proportion")
    return value


def sqlite_ro(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


class Inputs:
    def __init__(self):
        self.files = {}

    def track(self, path):
        path = Path(path)
        self.files[str(path)] = file_hash(path)
        return path

    def json(self, path):
        return json.loads(self.track(path).read_text())

    def rows(self, path):
        with self.track(path).open() as stream:
            return [json.loads(line) for line in stream]


def language_rows(summary, selection, expected, failures):
    p = summary["provenance"]
    require((p["model"], p["tokenizer"], p["ids"]["question_ids_sha256"], p["shots"]) ==
            (selection["lm"], selection["tokenizer"], selection["benchmark_ids"], 0),
            "language checkpoint, tokenizer, manifest or shot count changed")
    metrics = summary["metrics"]
    require(set(metrics) == set(expected) | {"KMMLU"} and
            summary["evidence"]["row_count"] == sum(expected.values()), "incomplete external language benchmark")
    out = []
    for task in [*sorted(expected), "KMMLU"]:
        m = metrics[task]
        fm = failures.get(task, Counter())
        n = expected.get(task)
        if task == "KMMLU":
            subjects = [t for t in expected if t.startswith("KMMLU/")]
            n = sum(expected[t] for t in subjects)
            fm = sum((failures.get(t, Counter()) for t in subjects), Counter())
            require(m["subjects"] == len(subjects) and
                    math.isclose(m["macro_accuracy"], sum(metrics[t]["accuracy"] for t in subjects)/len(subjects)),
                    "KMMLU subject-macro average mismatch")
        require(m["n"] == n and m["failures"] == sum(fm.values()) and m["context_overflow"] == fm["context_overflow"],
                f"language coverage or failure count differs for {task}")
        require(("acc_norm" in m) == (task == "KoBEST/hellaswag"), "unexpected normalized accuracy")
        out.append(dict(stage="lm", model="CP-1 Language", task=task, split="test",
                        planned_n=n, n=n, failures=m["failures"], context_overflow=m["context_overflow"],
                        context_overflow_pct=100*m["context_overflow"]/n,
                        empty_candidate_or_context=fm["empty_candidate_or_context"],
                        nonfinite_loglikelihood=fm["nonfinite_loglikelihood"], missing_rows=0,
                        accuracy_pct=100*unit(m["accuracy"]) if "accuracy" in m else None,
                        macro_f1=unit(m["macro_f1"]) if task.startswith("KoBEST/") else None,
                        acc_norm_pct=100*unit(m["acc_norm"]) if "acc_norm" in m else None,
                        macro_accuracy_pct=100*unit(m["macro_accuracy"]) if task == "KMMLU" else None,
                        checkpoint_sha256=selection["lm"]))
    return out


def visual_rows(summary, stage, selection, benchmark, counts, groups, parameters):
    p = summary["provenance"]
    model = p["model"]
    if stage == "smol":
        require((model["model"], model["revision"], model["processor"]) == (SMOL, SMOL_REVISION, SMOL_REVISION),
                "unexpected public model or processor revision")
        label, revision = "SmolVLM-256M", model["revision"]
    else:
        require((model["sha256"], model["tokenizer"]) == (selection["vlm"][stage], selection["tokenizer"]),
                f"selected VLM checkpoint or tokenizer changed: {stage}")
        label, revision = STAGES[stage], model["sha256"]
    require(p["benchmark"] == benchmark and benchmark["ids_sha256"] == selection["benchmark_ids"] and
            p["shots"] == 0 and p["greedy"] and p["max_new_tokens"] == {"TextVQA":64, "DocVQA":64, "K-MMBench":8},
            "visual benchmark manifest or decoding protocol changed")
    require(summary["evidence"]["row_count"] == sum(counts.values()) and summary["metrics"].keys() == VISUAL.keys(),
            "incomplete visual response set")
    rows = []
    for task, metric in VISUAL.items():
        m = summary["metrics"][task]
        failures = Counter(m["failure_counts"])
        n = counts[task]
        denominator = groups if task == "K-MMBench" else n
        require(m["metric"] == metric and m["scoring_denominator"] == denominator and m["row_count"] == n
                and 0 <= sum(failures.values()) <= n and m["context_overflow_fraction"] == failures["context_overflow"]/n
                and set(failures) <= {"empty_answer", "invalid_choice", "context_overflow"},
                f"invalid row coverage, scoring denominator or failure breakdown for {task}")
        rows.append(dict(stage=stage, model=label, parameters=parameters, task=task,
                         split="dev" if task == "K-MMBench" else "val", metric=metric, score_pct=100*unit(m["score"]),
                         planned_rows=n,row_count=n, scoring_denominator=denominator,
                         scoring_unit="question_group" if task == "K-MMBench" else "question",
                         failures=sum(failures.values()), context_overflow=failures["context_overflow"],
                         context_overflow_pct=100*m["context_overflow_fraction"], empty_answer=failures["empty_answer"],
                         invalid_choice=failures["invalid_choice"], missing_rows=0, checkpoint_or_revision=revision))
    return rows


def prompt_provenance(source, inputs, ids, visual_questions, metadata_hash):
    from evaluation.language import prompt_and_choices
    from evaluation.vqa_metrics import prompt

    metadata = source.json(inputs/"metadata.json")
    require(source.files[str(inputs/"metadata.json")] == metadata_hash, "unexpected language benchmark inputs")
    def digest(records):
        h = hashlib.sha256()
        for row in records:
            h.update(json.dumps(row,ensure_ascii=False,separators=(",",":")).encode()+b"\n")
        return h.hexdigest()
    def language_prompts():
        files = {}
        for row in ids:
            task = row["task"]
            if not task.startswith(("KoBEST/","KMMLU/")):
                continue
            path = inputs/"sources"/row["source"]
            if path not in files:
                key = task if task.startswith("KoBEST/") else f"KMMLU/data/{task.split('/')[1]}-test.csv"
                with source.track(path).open(encoding="utf-8-sig",newline="") as f:
                    files[path] = list(csv.DictReader(f)) if path.name.endswith(".csv-data") else [json.loads(l) for l in f]
                require(source.files[str(path)] == metadata["inputs"][key]["sha256"], "language prompt source changed")
            text,options,_ = prompt_and_choices(task,files[path][row["row"]])
            yield [task,row["id"],text,options]
    return dict(language_prompt_choices_sha256=digest(language_prompts()),
                visual_prompt_limits_sha256=digest([r["task"],r["id"],*prompt(r)] for r in visual_questions),
                language_template=inspect.getsource(prompt_and_choices),visual_template=inspect.getsource(prompt),
                hash_format="SHA-256 of manifest-ordered JSON arrays, compact UTF-8, newline after every row")


def processor_ranges(source, path, expected):
    ranges, counts = {}, Counter()
    with sqlite_ro(source.track(path)) as db:
        for task,blob in db.execute("select task,value from results"):
            stats = json.loads(blob)["processor"]
            values = {k:stats[k] for k in ("input_positions","visual_positions","native_context","frames",
                                            "local_crops","global_frames","max_new_tokens","generated_positions")}
            values.update(processor_height=stats["processor_image_hw"][0],processor_width=stats["processor_image_hw"][1])
            counts[task] += 1
            metrics = ranges.setdefault(task,{})
            for key,n in values.items():
                low,high = metrics.get(key,[n,n])
                metrics[key] = [min(low,n),max(high,n)]
    require(counts == expected, "incomplete per-row visual processor audit")
    return ranges


def internal(source, evaluation, tag, track, digest):
    result = source.json(evaluation/f"{tag}-internal.json")
    require((result["track"],result["split"],result["checkpoint_sha256"],result["seed"]) == (track,"test",digest,42)
            and result["evidence"]["batches"] > 0, f"unexpected internal Test source for {tag}")
    return result


def training_cost(source, rec):
    """Sum logical optimizer updates, and timed run segments including periodic VAL and writes."""
    run = Path(rec["run"])
    cursor = run
    seen = set()
    while cursor.resolve() not in seen:
        seen.add(cursor.resolve())
        info = source.json(cursor/"run.json")
        source.track(cursor/"metrics.jsonl")
        if not info.get("resume_from"):
            break
        cursor = Path(info["resume_from"]).parent
    updates = []
    sessions = []
    start = end = None
    for row in events(run):
        kind = row["event"]
        if kind == "resume":
            if start is not None:
                sessions.append(end-start)
            start = end = None
            continue
        if kind == "train":
            require(row["step"] == len(updates)+1 and row["seconds"] > 0, "incomplete update time series")
            updates.append(row)
        if "timestamp_utc" in row:
            end = datetime.fromisoformat(row["timestamp_utc"]).timestamp()
            if start is None:
                require(kind == "train", "missing first update in timed segment")
                start = end-row["seconds"]
    require(updates and len(updates) == rec["steps"] and updates[-1]["target_tokens"] == rec["target_tokens"]
            and updates[-1]["question_exposures"] == rec["exposures"], "training cost cursor differs from selection")
    sessions.append(end-start)
    seconds = sum(r["seconds"] for r in updates)
    require(sum(sessions)+0.01 >= seconds, "inconsistent training clock")
    return dict(training_update_hours=seconds/3600, training_wall_hours=sum(sessions)/3600,
                peak_allocated_gib=max(r["peak_allocated_bytes"] for r in updates)/GIB,
                peak_reserved_gib=max(r["peak_reserved_bytes"] for r in updates)/GIB)


def teacher_report(source, data, teacher, expected_hash):
    pairs = source.rows(data/"paired.jsonl")
    accepted = {r["id"]:r for r in pairs}
    quotas = Counter(r["task"] for r in pairs)
    require(source.files[str(data/"paired.jsonl")] == expected_hash and len(accepted) == len(pairs)
            and quotas == QUOTAS["paired"], "wrong Teacher pairs or quotas")
    by_task = Counter()
    unique = set()
    over = set()
    prompt_hash = hashlib.sha256()
    prompts = {}
    settings = []
    review_rounds = []
    seconds = peak = 0
    scans = [teacher, *sorted(teacher.glob("round-[0-9][0-9][0-9]"))]
    for index, folder in enumerate(scans):
        audit, = source.rows(folder/"replacement-audit.jsonl")
        require(audit["round"] == index, "missing Teacher round")
        review_rounds.append(audit)
        over.update(audit["over_context"])
        cache = source.track(folder/"responses.sqlite")
        with sqlite_ro(cache) as db:
            meta = json.loads(db.execute("select value from run where key='settings'").fetchone()[0])
            require(meta["source"] == audit["source_sha256"], "Teacher source mismatch")
            settings.append({k:v for k,v in meta.items() if k != "source"})
            counts = Counter()
            for key, blob in db.execute("select id,record from responses order by id"):
                r = json.loads(blob)
                require(key == r["id"] and key not in unique and r["teacher_revision"] == meta["revision"],
                        "duplicate or stale Teacher generation")
                if key in accepted:
                    require(accepted[key]["review_key"] == r["review_key"], "reviewed pair references a different response")
                unique.add(key)
                counts[r["task"]] += 1
                seconds += r["seconds"]
                peak = max(peak, r["peak_allocated_bytes"])
                require(r["teacher_prompt"].startswith(r["prompt"]+"\n"), "Teacher prompt template differs")
                suffix = r["teacher_prompt"][len(r["prompt"])+1:]
                require(prompts.setdefault(r["task"],suffix) == suffix, "inconsistent Teacher prompt")
                prompt_hash.update(json.dumps([key,r["teacher_prompt"]],ensure_ascii=False).encode()+b"\n")
            require(counts == audit["attempts_by_task"], "missing Teacher generations")
            by_task.update(counts)
    require(accepted.keys() <= unique and over <= unique and accepted.keys().isdisjoint(over)
            and all(meta == settings[0] for meta in settings) and review_rounds[-1]["cumulative_accepted"] == len(pairs)
            and not review_rounds[-1]["remaining_by_task"], "incomplete Teacher audit")
    total, passed = len(unique), len(pairs)+len(over)
    return dict(generated=total, review_passed=passed, rejected=total-passed, review_rejection_pct=100*(total-passed)/total,
                over_context=len(over), accepted=len(pairs), excluded_total=total-len(pairs),
                generation_hours=seconds/3600, peak_allocated_gib=peak/GIB, settings=settings[0],
                prompt_suffix_by_task=prompts, rendered_prompt_sha256=prompt_hash.hexdigest(), paired_sha256=expected_hash,
                by_task={t:dict(generated=by_task[t],accepted=n) for t,n in quotas.items()}, rounds=review_rounds)


def validate_cp5(stages, paired):
    a, b = stages["extra_sft"], stages["kd"]
    fields = ("parent","tokenizer","seed","train_manifest","val_manifest","scheduler","paired_question_order_sha256","target_tokens")
    require(all(a[k] == b[k] for k in fields) and a["parent"] == {"parent": stages["sft"]["checkpoint_sha256"]}
            and paired["parent_sha256"] == stages["sft"]["checkpoint_sha256"] and paired["target_tokens"] == a["target_tokens"]
            and paired["train_manifest"] == a["train_manifest"] and paired["question_order"] == a["paired_question_order_sha256"]
            and paired["question_exposures"] == {s:stages[s]["exposures"] for s in ("extra_sft","kd")}
            and paired["branches"] == {s:stages[s]["final_val_ce"] for s in ("extra_sft","kd")},
            "CP-5 branches differ in parent, target budget, question order, exposure record or validation")


def consolidate(args):
    src = Inputs()
    selection = src.json(args.evaluation/"selection.json")
    selected = src.json(args.vlm/"alignment-selection.json")
    finalists = src.json(args.vision/"selection-finalists.json")
    winner = selected["variant"]
    candidate_ids = finalists["alignment_candidates"]
    require(len(set(candidate_ids)) == len(candidate_ids) and selected["by_candidate"].keys() == set(candidate_ids)
            and winner in candidate_ids, "alignment selection and entrants disagree")
    align = [src.json(args.vlm/f"alignment-{name}.json") for name in candidate_ids]
    for rec in align:
        v = rec["variant"]
        require(rec["parent"] == {"vision":finalists["evidence"][v]["checkpoint_sha256"], "language":selection["lm"]}
                and rec["stage"] == "alignment" and rec["final_val_ce"] == selected["by_candidate"][v]
                and (rec["exposures"],rec["steps"]) == (20_000,1250) and rec["tokenizer"] == selection["tokenizer"]
                and all(rec[k] == align[0][k] for k in ("val_manifest","train_manifest","exposures_sha256","seed",
                       "target_tokens","scheduler","lr_schedule_sha256","initial_connector_sha256")),
                "unmatched alignment comparison")
    best = next(r for r in align if r["variant"] == winner)
    require(selected["checkpoint"] == best["checkpoint"] and
            all(best["final_val_ce"] < r["final_val_ce"] for r in align if r is not best), "incorrect alignment winner")
    stages = {stage:src.json(args.vlm/f"{stage}-{winner}.json") for stage in STAGES}
    require(selection["vlm"] == {s:r["checkpoint_sha256"] for s,r in stages.items()} and
            all((r["stage"],r["variant"],r["val_manifest"],r["tokenizer"]) ==
                (s,winner,best["val_manifest"],selection["tokenizer"]) for s,r in stages.items()),
            "selection disagrees with staged training runs")
    for s,parent in (("joint",best),("sft",stages["joint"])):
        require(stages[s]["parent"] == {"parent":parent["checkpoint_sha256"]} and stages[s]["exposures"] == 10_000,
                f"invalid one-epoch {s} run")
    paired = src.json(args.vlm/"cp5-comparison.json")
    validate_cp5(stages,paired)
    final_demo = src.json(args.evaluation/"demo.json")
    chosen = final_demo["selection"]
    require(chosen == selection["demo"] == src.json(args.vlm/"demo-selection.json") and
            chosen["sha256"] == stages[chosen["stage"]]["checkpoint_sha256"] and
            chosen["val_ce"] == stages[chosen["stage"]]["final_val_ce"] and
            all(chosen["val_ce"] < r["final_val_ce"] for s,r in stages.items() if s != chosen["stage"]),
            "demo checkpoint disagrees with validation selection")
    teacher = teacher_report(src,args.data,args.teacher,paired["train_manifest"])
    alignment = [dict(variant=r["variant"],selected=r["variant"] == winner,val_ce=r["final_val_ce"],
                      target_tokens=r["target_tokens"],question_exposures=r["exposures"],steps=r["steps"],
                      lr_schedule_sha256=r["lr_schedule_sha256"],exposures_sha256=r["exposures_sha256"],
                      checkpoint_sha256=r["checkpoint_sha256"],**training_cost(src,r)) for r in align]
    vision = []
    common_split = None
    for role,v in (("B0","b0"),("Final",winner),("DeiT-S/16","deit-s16")):
        digest = selection["vision"][v]
        trained = src.json(args.vision/f"{v}.json")
        config = src.json(Path(trained["run"])/"run.json")["config"]["model"]
        result = internal(src,args.evaluation,v,"vision",digest)
        if common_split is None:
            common_split = trained["split_hashes"]
        require(trained["checkpoint_sha256"] == digest and trained["seed"] == 42 and not trained["pilot"]
                and trained["final_validation"]["epoch"] == 10 and trained["split_hashes"] == common_split
                and result["data_sha256"] == common_split["test"] and result["metrics"]["images"] == 5000,
                "incompatible Vision classification comparison")
        stats, m = trained["summary"], result["metrics"]
        vision.append(dict(role=role,variant=v,test_top1_pct=100*unit(m["top1"]),test_ce=m["ce"],images=m["images"],
                           parameters=stats["parameters"],gflops=count(config)["gflops_per_image"],
                           training_wall_hours=stats["total_training_wall_hours"],
                           peak_allocated_gib=stats["peak_allocated_bytes"]/GIB,checkpoint_sha256=digest))
        if role == "Final":
            classifier_params = stats["parameters"]
            head_params = (config["dim"]+1)*config["num_classes"]
    language_summary = src.json(args.evaluation/"language/summary.json")
    ids = src.rows(args.benchmark_ids)
    require(src.files[str(args.benchmark_ids)] == selection["benchmark_ids"], "fixed benchmark IDs changed")
    language_counts = Counter(r["task"] for r in ids if r["task"].startswith(("KoBEST/","KMMLU/")))
    require(sum(language_counts.values()) == 6361 and sum(t.startswith("KMMLU/") for t in language_counts) == 45,
            "incorrect official language evaluation set")
    failures = {}
    db_path = src.track(args.evaluation/"language/responses.sqlite")
    with sqlite_ro(db_path) as db:
        for task, blob in db.execute("select task,result from responses"):
            fail = json.loads(blob)["failure"]
            if fail:
                failures.setdefault(task,Counter())[fail] += 1
    language = language_rows(language_summary,selection,language_counts,failures)
    benchmark = src.json(args.visual_data/"metadata.json")
    questions = src.rows(args.visual_data/"questions.jsonl")
    require(src.files[str(args.visual_data/"questions.jsonl")] == benchmark["questions_sha256"], "visual manifest changed")
    counts = Counter(r["task"] for r in questions)
    require(counts == benchmark["scoring_rows"] == {"TextVQA":1000,"DocVQA":1000,"K-MMBench":4329},
            "incorrect external visual benchmark size")
    groups = len({r["group"] for r in questions if r["task"] == "K-MMBench"})
    native = src.json(args.native)["results"]
    smol, = (r for r in native if r["model"] == SMOL and r["revision"] == SMOL_REVISION)
    with src.track(args.architecture).open() as f:
        parts = {r["architecture"]:int(r["unique_parameters"]) for r in csv.DictReader(f)}
    student_params = classifier_params-head_params+parts["Decoder"]+parts["Connector"]
    visual, costs, visual_provenance, processors = [], [], {}, {}
    for s in [*STAGES, "smol"]:
        report = src.json(args.evaluation/f"visual-{s}/summary.json")
        visual_provenance[s] = report["provenance"]
        processors[s] = processor_ranges(src,args.evaluation/f"visual-{s}/responses.sqlite",counts)
        visual.extend(visual_rows(report,s,selection,benchmark,counts,groups,
                                  smol["parameters"] if s == "smol" else student_params))
        profile = report["generation_profile"]
        require((profile["warmup"],profile["repeats"],profile["measurements"],len(profile["samples"])) == (20,100,100,100),
                "incorrect generation profile")
        for scope,timing in [("fixed greedy profile",profile)]+[(t,m.get("generation_timing",{})) for t,m in report["metrics"].items()]:
            costs.append(dict(stage=s,model=STAGES.get(s,"SmolVLM-256M"),scope=scope,
                              measurements=timing.get("measurements",0),
                              **{k:timing.get(k) for k in ("generated_positions","generated_positions_per_second",
                                 "wall_latency_ms_median","wall_latency_ms_p95","preprocessing_wall_ms_median",
                                 "model_wall_ms_median","cuda_elapsed_ms_median","cuda_elapsed_ms_p95",
                                 "peak_allocated_bytes","peak_reserved_bytes")}))
    ds = src.json(args.data/"dataset.json")
    require(ds["stages"]["test"]["sha256"] == selection["internal_vlm_test"] and
            ds["stages"]["val"]["sha256"] == best["val_manifest"], "internal VLM splits disagree")
    post, details = [], []
    lm = internal(src,args.evaluation,"lm","language",selection["lm"])
    details.append(dict(stage="lm",model="CP-1 Language",split="test",task="all",ce=lm["metrics"]["task_ce"],
                        targets=sum(BUDGETS["test"]),examples=None,checkpoint_sha256=selection["lm"]))
    for lang, n in zip(("ko","en"),BUDGETS["test"]):
        m = lm["metrics"]["by_language"][lang]
        require(m["targets"] == n,"incorrect CP-1 internal Test token budget")
        details.append(dict(stage="lm",model="CP-1 Language",split="test",task=lang,ce=m["ce"],targets=n,
                            examples=None,checkpoint_sha256=selection["lm"]))
    for s,r in stages.items():
        result = internal(src,args.evaluation,s,"multimodal",r["checkpoint_sha256"])
        require(result["data_sha256"] == selection["internal_vlm_test"] and result["samples"] == 1000
                and result["tokenizer_sha256"] == selection["tokenizer"], "internal VLM Test selection changed")
        for split,metrics in (("val",r["by_task"]),("test",result["metrics"]["by_task"])):
            sizes = ds["stages"][split]["counts"]
            require(metrics.keys() == sizes.keys(), "incomplete VLM task-wise CE")
            for task,m in sorted(metrics.items()):
                details.append(dict(stage=s,model=STAGES[s],split=split,task=task,ce=m["ce"],targets=m["targets"],
                                    examples=sizes[task],checkpoint_sha256=r["checkpoint_sha256"]))
        cost = training_cost(src,r)
        teacher_hours = teacher["generation_hours"] if s == "kd" else 0
        post.append(dict(stage=s,model=STAGES[s],parameters=student_params,val_ce=r["final_val_ce"],
                         test_ce=result["metrics"]["task_ce"],target_tokens=r["target_tokens"],steps=r["steps"],
                         question_exposures=r["exposures"],**cost,teacher_generation_hours=teacher_hours,
                         stage_plus_teacher_hours=cost["training_wall_hours"]+teacher_hours,
                         checkpoint_sha256=r["checkpoint_sha256"],selected_demo=s == chosen["stage"]))
    all_scores = {(r["stage"],r["task"]):r["score_pct"] for r in visual}
    lookup = {r["stage"]:r for r in post}
    comparisons = []
    for first,second in (("joint","sft"),("sft","extra_sft"),("extra_sft","kd")):
        a,b = lookup[first],lookup[second]
        matched = first == "extra_sft"
        comparisons.append(dict(from_stage=first,to_stage=second,val_ce_delta=b["val_ce"]-a["val_ce"],
                                test_ce_delta=b["test_ce"]-a["test_ce"],common_target_tokens=paired["target_tokens"] if matched else None,
                                from_target_tokens=a["target_tokens"],to_target_tokens=b["target_tokens"],
                                from_question_exposures=a["question_exposures"],to_question_exposures=b["question_exposures"],
                                from_steps=a["steps"],to_steps=b["steps"],from_stage_plus_teacher_hours=a["stage_plus_teacher_hours"],
                                to_stage_plus_teacher_hours=b["stage_plus_teacher_hours"],
                                **{f"{t}_delta_pp":all_scores[second,t]-all_scores[first,t] for t in VISUAL}))
    provenance = dict(selection=selection,alignment=selected,cp5=paired,language=language_summary["provenance"],
                      visual=visual_provenance,processor_ranges=processors,
                      prompts=prompt_provenance(src,args.language_inputs,ids,questions,language_summary["provenance"]["ids"]["input_metadata_sha256"]),
                      inputs=src.files,units=dict(
                      scores="External accuracy and visual scores are percentages. Macro-F1 and CE retain native units.",
                      delta="Later stage minus earlier stage. External benchmark differences use percentage points.",
                      training_update_hours="Sum of synchronized optimizer-update wall times on the retained training trajectory.",
                      training_wall_hours="VLM first timed update start through final logged checkpoint per retained run segment, including VAL and checkpoint writes. Excludes startup, discarded work and idle gaps between resumes.",
                      teacher_generation_hours="Sum of timed Teacher image read, preprocess and synchronized response generation for every attempted question; excludes model loading and review.",
                      stage_plus_teacher_hours="Current stage training_wall_hours plus Teacher generation for KD. Shared ancestor training is excluded.",
                      gflops="One image, forward convolution and matrix products, multiply-add counts as two operations.",
                      parameters="Vision classifier and dense head included for Vision. Student removes classifier head and adds shared Decoder and Connector. SmolVLM uses native model parameters."))
    return {"vision-test":vision,"language-benchmarks":language,"visual-benchmarks":visual,"post-training":post,
            "alignment":alignment,"cp5-comparison":comparisons,"internal-test":details,"inference-costs":costs},teacher,final_demo,provenance


def save_figures(tables, root):
    colors = ("#245477","#B75F33","#38755B","#80609B","#796D43")
    def save(fig, name):
        fig.savefig(root/(name+".png"), dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    v = tables["vision-test"]
    fig, ax = plt.subplots(figsize=(7.1,3.5),layout="constrained")
    bars = ax.bar([f"{r['role']} ({r['variant']})" for r in v],[r["test_top1_pct"] for r in v],color=colors[:3])
    ax.bar_label(bars,fmt="%.2f",padding=3)
    ax.set(ylim=(0,105),ylabel="Test Top-1 (%)",title="ImageNet-100 · 5,000 test images")
    save(fig,"vision-test")

    lang = tables["language-benchmarks"]
    kb = [r for r in lang if r["task"].startswith("KoBEST/")]
    subjects = sorted((r for r in lang if r["task"].startswith("KMMLU/")),key=lambda r:r["accuracy_pct"])
    fig, (ax, bx) = plt.subplots(2,1,figsize=(8.1,6.0),layout="constrained")
    x = np.arange(len(kb))
    ax.bar(x-.16,[r["accuracy_pct"] for r in kb],.32,label="Accuracy",color=colors[0])
    ax.bar(x+.16,[100*r["macro_f1"] for r in kb],.32,label="Macro-F1 × 100",color=colors[1])
    ax.set(xticks=x,xticklabels=[r["task"].split("/")[1] for r in kb],ylim=(0,105),ylabel="Score (%)",
           title="CP-1 Language · KoBEST official test · zero-shot")
    ax.legend(frameon=False,ncols=2)
    bx.scatter(range(1,len(subjects)+1),[r["accuracy_pct"] for r in subjects],s=19,color=colors[0])
    macro = next(r["macro_accuracy_pct"] for r in lang if r["task"] == "KMMLU")
    bx.axhline(macro,color=colors[1],label=f"Subject macro-average {macro:.2f}%")
    bx.set(ylim=(0,105),xlabel="Subject rank by accuracy",ylabel="Accuracy (%)",
           title="CP-1 Language · KMMLU fixed 40 questions per subject")
    bx.legend(frameon=False)
    save(fig,"language-benchmarks")

    visual = tables["visual-benchmarks"]
    fig, axes = plt.subplots(1,3,figsize=(11.5,3.6),sharey=True,layout="constrained")
    for ax,task in zip(axes,VISUAL):
        rows = [r for r in visual if r["task"] == task]
        ax.bar(range(len(rows)),[r["score_pct"] for r in rows],color=colors)
        ax.set(xticks=range(len(rows)),xticklabels=[r["model"] for r in rows],
               title=f"{task} · {rows[0]['metric'].replace('_',' ')}",ylim=(0,102))
        ax.tick_params(axis="x",labelrotation=48)
    axes[0].set_ylabel("Score (%)")
    save(fig,"visual-benchmarks")

    post = tables["post-training"]
    x = np.arange(len(post))
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    ax.bar(x-.17,[r["val_ce"] for r in post],.34,label="VAL",color=colors[0])
    ax.bar(x+.17,[r["test_ce"] for r in post],.34,label="Test",color=colors[1])
    ax.set(ylabel="Target-token cross-entropy",title="Internal held-out loss")
    ax.legend(frameon=False)
    bx.bar(x,[r["training_wall_hours"] for r in post],label="Student stage",color=colors[0])
    bx.bar(x,[r["teacher_generation_hours"] for r in post],bottom=[r["training_wall_hours"] for r in post],
           label="Teacher generation",color=colors[2])
    bx.set(ylabel="Single-GPU hours",title="Incremental stage cost")
    bx.legend(frameon=False)
    for ax in (ax,bx):
        ax.set_xticks(x,[r["model"] for r in post],rotation=30)
    save(fig,"post-training")


def write_json(path, contents):
    path.write_text(json.dumps(contents,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")


def publish(args):
    tables,teacher,demo,provenance = consolidate(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp)
        for name,rows in tables.items():
            with (folder/(name+".csv")).open("w",encoding="utf8",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        write_json(folder/"teacher-review.json",teacher)
        write_json(folder/"demo.json",demo)
        save_figures(tables,folder)
        provenance["outputs"] = {p.name:file_hash(p) for p in sorted(folder.iterdir())}
        write_json(folder/"provenance.json",provenance)
        if args.output.exists():
            require(all(p.is_file() and file_hash(p) == file_hash(folder/p.name) for p in args.output.iterdir())
                    and {p.name for p in args.output.iterdir()} == {p.name for p in folder.iterdir()},
                    "different consolidated report already exists; use another --output directory")
        else:
            folder.rename(args.output)
    print(f"Final tables, figures and evidence manifest: {args.output}",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name,default in (("evaluation","results/final-evaluation"),("vlm","results/vlm-20261128"),
                         ("vision","results/vision-full-20261128"),("data","data-cache/multimodal"),
                         ("teacher","runs/vlm-series-20261128/teacher"),("visual-data","data-cache/visual-benchmarks"),
                         ("benchmark-ids","data-cache/evaluation-ids/questions.jsonl"),
                         ("language-inputs","data-cache/benchmark-inputs"),
                         ("architecture","results/architecture-20261128/parameters.csv"),
                         ("native","results/native-inference-20261128.json"),("output","results/final-report")):
        cli.add_argument("--"+name,type=Path,default=Path(default))
    publish(cli.parse_args())
