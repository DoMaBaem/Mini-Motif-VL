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
from data.cp5_source import AUDIT, MANIFEST, verify_source
from data.multimodal import SOURCE_STAGES, require_verified_data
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
    training_data = Path(MANIFEST).stem if stage in SOURCE_STAGES else stage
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
    if stage in SOURCE_STAGES:
        result.update({k:setup[k] for k in ("question_order_sha256","trainable_parameters","total_parameters",
                                            "update_routing_bias","adaptation")})
        if stage=="lora":
            result["lora"] = setup["lora"]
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
        variant=load(args.results/"alignment-selection.json")["variant"]
        sft_result=load(args.results/f"sft-{variant}.json")
        cp4=sft_result["checkpoint"]
        parent_hash=file_hash(Path(cp4))
        if parent_hash != sft_result["checkpoint_sha256"]:
            raise ValueError("CP-4 differs from the selected parent checkpoint")
        if args.phase == "cp5":
            from training.multimodal import STAGE_CONFIG, approved_lora
            from dataclasses import asdict
            approved = asdict(approved_lora(load(STAGE_CONFIG)))
        source = verify_source(args.data,args.tokenizer)
        branches = []
        for stage in SOURCE_STAGES if args.phase=="cp5" else ("extra_sft",):
            result=stage_run(args,stage,variant,"--parent",cp4)
            identity = dict(parent={"parent":parent_hash}, seed=42, tokenizer=source["tokenizer_sha256"],
                            train_manifest=source["sha256"],val_manifest=source["validation_sha256"],
                            question_order_sha256=source["question_order_sha256"],exposures_sha256=source["exposures_sha256"],
                            target_tokens=source["target_tokens"],exposures=source["exposures"],steps=source["steps"])
            if any(result[k]!=v for k,v in identity.items()):
                raise ValueError("CP-5 branch differs from the fixed source, exposure order or effective token budget")
            if stage=="extra_sft":
                if result["adaptation"]!="full" or result["trainable_parameters"]!=result["total_parameters"]:
                    raise ValueError("additional SFT must update the full Student")
            elif (result["adaptation"]!="lora" or result["update_routing_bias"]
                  or not 0 < result["trainable_parameters"] < result["total_parameters"]
                  or json.loads(json.dumps(approved))!=result["lora"]):
                raise ValueError("adapter training differs from the approved LoRA configuration")
            branches.append(result)
        if args.phase=="cp5-full":
            return
        if any(branches[0][k]!=branches[1][k] for k in ("scheduler","lr_schedule_sha256")):
            raise ValueError("CP-5 branches used different optimizer or learning rate schedules")
        keep(args.results/"cp5-comparison.json",dict(
            parent_sha256=parent_hash,target_tokens=source["target_tokens"],steps=source["steps"],
            train_manifest=source["sha256"],val_manifest=source["validation_sha256"],
            source_audit_sha256=file_hash(args.data/AUDIT),question_order=source["question_order_sha256"],
            exposures_sha256=source["exposures_sha256"],lr_schedule_sha256=branches[0]["lr_schedule_sha256"],
            question_exposures={r["stage"]:r["exposures"] for r in branches},
            trainable_parameters={r["stage"]:r["trainable_parameters"] for r in branches},
            branches={r["stage"]:r["final_val_ce"] for r in branches}))
        candidates=[load(args.results/f"{stage}-{variant}.json") for stage in ("joint","sft",*SOURCE_STAGES)]
        best=min(candidates,key=lambda r:r["final_val_ce"])
        if sum(r["final_val_ce"]==best["final_val_ce"] for r in candidates)!=1:
            raise ValueError("exact tie in demo checkpoint validation; selection requires review")
        keep(args.results/"demo-selection.json",dict(stage=best["stage"],checkpoint=best["checkpoint"],
             sha256=best["checkpoint_sha256"],metric="common 1000-example VAL CE",val_ce=best["final_val_ce"]))


if __name__=="__main__":
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("alignment-sft","cp5-full","cp5"),required=True)
    p.add_argument("--data",type=Path,default=Path("data-cache/multimodal"))
    p.add_argument("--tokenizer",type=Path,default=Path("data-cache/tokenizers-200m/super32/tokenizer.json"))
    p.add_argument("--vision",type=Path,default=Path("results/vision-full-20261128"))
    p.add_argument("--results",type=Path,default=Path("results/vlm-20261128"))
    p.add_argument("--runs",type=Path,default=Path("runs/vlm-series-20261128"))
    run(p.parse_args())
