"""Train each selected alignment candidate, then CP-3/4 and the matched CP-5 branches."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data.language import FINAL_CHECKPOINT, TRAIN_TARGETS, file_hash
from data.multimodal import require_verified_data
from evaluation.artifacts import atomic_json, read_summary


def load(path):
    return json.loads(path.read_text())


def keep(path, result):
    existing = read_summary(path)
    if existing is not None:
        if existing != result:
            raise ValueError(f"result provenance differs: {path}")
    else:
        atomic_json(path, result)


def logged(tag, command):
    subprocess.run(["bash","scripts/run_logged.sh",tag,sys.executable,"-m",*map(str,command)],check=True)


def last_checkpoint(root, stage):
    from training.multimodal import CP

    finals = list(root.glob(f"*/{CP[stage]}.pt"))
    if len(finals) > 1:
        raise ValueError(f"multiple terminal checkpoints in {root}")
    if finals:
        return finals[0]
    choices = sorted(root.glob("*/step-[0-9][0-9][0-9][0-9][0-9][0-9].pt"),
                     key=lambda p: p.name, reverse=True)
    if len(choices) > 1 and choices[0].name == choices[1].name:
        raise ValueError(f"ambiguous checkpoint lineage in {root}")
    return choices[0] if choices else None


def stage_run(args, stage, variant, *inputs):
    label = f"{stage}-{variant}"
    root = args.runs / label
    root.mkdir(parents=True,exist_ok=True)
    completed = [p for p in root.glob("*/summary.json") if read_summary(p) is not None]
    if not completed:
        resume = last_checkpoint(root, stage)
        recovery = ["--resume", resume] if resume else []
        logged(label,["training.multimodal","--stage",stage,"--data",args.data,
                      "--tokenizer",args.tokenizer,"--runs",root,*inputs,*recovery])
        completed = [p for p in root.glob("*/summary.json") if read_summary(p) is not None]
    if len(completed) != 1:
        raise RuntimeError(f"inspect existing run in {root} and resume its latest compatible checkpoint")
    run = completed[0].parent
    setup, summary = load(run/"run.json"), load(completed[0])
    if setup["stage"] != stage or setup["variant"] != variant or setup["tokenizer"] != file_hash(args.tokenizer):
        raise ValueError(f"different existing stage: {label}")
    # Parent checks also protect re-entry after a different winner or LM has been supplied.
    input_paths = dict(zip(inputs[::2], inputs[1::2]))
    parent = {key.removeprefix("--"): file_hash(Path(path)) for key,path in input_paths.items()}
    if parent != setup["parent"]:
        raise ValueError(f"different checkpoint parent: {label}")
    training_data = "paired" if stage in ("extra_sft", "kd") else stage
    if (setup["train"] != file_hash(args.data / f"{training_data}.jsonl") or
            setup["val"] != file_hash(args.data / "val.jsonl")):
        raise ValueError(f"different existing training or validation manifest: {label}")
    ckpt = run / summary["checkpoint"]
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    digest = file_hash(ckpt)
    if "checkpoint_sha256" in summary and summary["checkpoint_sha256"] != digest:
        raise ValueError(f"completed checkpoint digest differs from summary: {label}")
    val, stamps = [], []
    with (run/"metrics.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "validation":
                val.append(row)
            if row["event"] == "checkpoint" and row["path"] == ckpt.name:
                stamps.append(row)
    if not stamps:
        from training.multimodal import load as load_checkpoint, verify_resume
        saved = load_checkpoint(ckpt)
        if (not saved["complete"] or saved["step"] != summary["steps"]
                or saved["targets"] != summary["target_tokens"]):
            raise ValueError("unverified legacy terminal checkpoint")
        verify_resume(ckpt, saved, setup)
        del saved
    elif len(stamps) != 1 or (stamps[0]["sha256"], stamps[0]["step"], stamps[0]["target_tokens"]) != (
            digest, summary["steps"], summary["target_tokens"]):
        raise ValueError(f"completed checkpoint digest or cursor differs from log: {label}")
    end = val[-1]
    if (end["step"] != setup["steps"] or summary["steps"] != end["step"]
            or end["target_tokens"] != summary["target_tokens"]):
        raise ValueError("incomplete terminal validation")
    from analysis.language_curves import ensure_export
    ensure_export(run, args.results / "curves" / label)
    result = dict(run=str(run),stage=stage,variant=variant,parent=parent,seed=setup["seed"],
                  tokenizer=setup["tokenizer"],train_manifest=setup["train"],val_manifest=setup["val"],
                  scheduler=setup["scheduler"],lr_schedule_sha256=setup["lr_schedule_sha256"],
                  exposures_sha256=setup["ordered_exposures_sha256"],initial_connector_sha256=setup["initial_connector_sha256"],
                  checkpoint=str(ckpt),checkpoint_sha256=digest,
                  code=setup["code"]["commit"],exposures=summary["exposures"],steps=summary["steps"],
                  target_tokens=summary["target_tokens"],final_val_ce=end["ce"],by_task=end["by_task"])
    if training_data == "paired":
        result["paired_question_order_sha256"] = setup["paired_question_order_sha256"]
    keep(args.results/(label+".json"),result)
    return result


def run(args):
    require_verified_data(args.data)
    args.results.mkdir(parents=True,exist_ok=True)
    if args.phase == "alignment-sft":
        language_runs = list(Path("runs").glob("cp1-language-*/summary.json"))
        if len(language_runs) != 1:
            raise ValueError("expected exactly one completed CP-1 Language")
        lm = language_runs[0].parent / FINAL_CHECKPOINT
        lm_summary = load(language_runs[0])
        with (lm.parent/"metrics.jsonl").open() as stream:
            stamps = [row for line in stream if (row:=json.loads(line))["event"] == "checkpoint"
                      and row["path"] == FINAL_CHECKPOINT]
        if (lm_summary["checkpoint"] != FINAL_CHECKPOINT or lm_summary["target_tokens"] != TRAIN_TARGETS
                or len(stamps) != 1 or stamps[0]["target_tokens"] != lm_summary["target_tokens"]
                or stamps[0]["sha256"] != file_hash(lm)):
            raise ValueError("common final language checkpoint failed provenance verification")
        finalists = load(args.vision/"selection-finalists.json")
        aligned = []
        for variant in finalists["alignment_candidates"]:
            vision = Path(finalists["evidence"][variant]["checkpoint"])
            if file_hash(vision) != finalists["evidence"][variant]["checkpoint_sha256"]:
                raise ValueError("selected Vision checkpoint checksum mismatch")
            aligned.append(stage_run(args,"alignment",variant,"--vision",vision,"--language",lm))
        for rec in aligned:
            if (rec["exposures"],rec["steps"]) != (20000,1250):
                raise ValueError("incorrect alignment budget")
            if any(rec[k] != aligned[0][k] for k in ("seed","tokenizer","train_manifest","val_manifest",
                                                        "target_tokens","scheduler","lr_schedule_sha256",
                                                        "exposures_sha256","initial_connector_sha256")):
                raise ValueError("unmatched alignment candidates")
        winner=min(aligned,key=lambda r:r["final_val_ce"])
        if sum(r["final_val_ce"]==winner["final_val_ce"] for r in aligned) != 1:
            raise ValueError("exact tie on the final 500-caption validation; selection requires review")
        keep(args.results/"alignment-selection.json",dict(variant=winner["variant"],checkpoint=winner["checkpoint"],
             by_candidate={r["variant"]:r["final_val_ce"] for r in aligned},metric="final caption VAL CE"))
        require_verified_data(args.data)
        joint=stage_run(args,"joint",winner["variant"],"--parent",winner["checkpoint"])
        stage_run(args,"sft",winner["variant"],"--parent",joint["checkpoint"])
    else:
        from data.teacher import verify_paired
        paired = verify_paired(args.data)
        variant=load(args.results/"alignment-selection.json")["variant"]
        sft_result=load(args.results/f"sft-{variant}.json")
        cp4=sft_result["checkpoint"]
        if file_hash(Path(cp4)) != sft_result["checkpoint_sha256"]:
            raise ValueError("CP-4 differs from the selected parent checkpoint")
        branches=[stage_run(args,stage,variant,"--parent",cp4) for stage in ("extra_sft","kd")]
        fields = ("parent", "seed", "tokenizer", "train_manifest", "val_manifest", "scheduler",
                  "paired_question_order_sha256", "target_tokens")
        if branches[0]["train_manifest"] != paired["sha256"] or any(
                branches[0][key] != branches[1][key] for key in fields):
            raise ValueError("CP-5 branches differ in reviewed questions, ordering, parents, settings or target budget")
        keep(args.results/"cp5-comparison.json",dict(
            parent_sha256=file_hash(Path(cp4)),target_tokens=branches[0]["target_tokens"],
            train_manifest=paired["sha256"],question_order=branches[0]["paired_question_order_sha256"],
            question_exposures={r["stage"]:r["exposures"] for r in branches},
            branches={r["stage"]:r["final_val_ce"] for r in branches}))
        candidates=[load(args.results/f"{stage}-{variant}.json") for stage in ("joint","sft","extra_sft","kd")]
        best=min(candidates,key=lambda r:r["final_val_ce"])
        if sum(r["final_val_ce"]==best["final_val_ce"] for r in candidates)!=1:
            raise ValueError("exact tie in demo checkpoint validation; selection requires review")
        keep(args.results/"demo-selection.json",dict(stage=best["stage"],checkpoint=best["checkpoint"],
             sha256=best["checkpoint_sha256"],metric="common 1000-example VAL CE",val_ce=best["final_val_ce"]))


if __name__=="__main__":
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("alignment-sft","cp5"),required=True)
    p.add_argument("--data",type=Path,default=Path("data-cache/multimodal"))
    p.add_argument("--tokenizer",type=Path,default=Path("data-cache/tokenizers-200m/super32/tokenizer.json"))
    p.add_argument("--vision",type=Path,default=Path("results/vision-full-20261128"))
    p.add_argument("--results",type=Path,default=Path("results/vlm-20261128"))
    p.add_argument("--runs",type=Path,default=Path("runs/vlm-series-20261128"))
    run(p.parse_args())
