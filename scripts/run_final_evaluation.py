"""Score the VAL-selected study checkpoints, then generate a fixed held-out demonstration."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data.language import FINAL_CHECKPOINT, file_hash
from evaluation.artifacts import atomic_json, read_summary
from evaluation.cp5_selection import STAGES, validate_cp5
from scripts.run_vlm_series import load, logged


def keep(path, value):
    existing = read_summary(path)
    if existing is None:
        atomic_json(path, value)
    elif existing != value:
        raise ValueError(f"final evaluation provenance differs: {path}")


def checked(item):
    path = Path(item["checkpoint"])
    if file_hash(path) != item["checkpoint_sha256"]:
        raise ValueError(f"checkpoint checksum mismatch: {path}")
    return path


def profile_selected_vision(out, aligned, vision, hashes):
    for variant in dict.fromkeys(("b0", aligned)):
        checkpoint = vision[variant]
        output = out / f"{variant}-operator-profile.json"
        if output.exists():
            if load(output)["checkpoint_sha256"] != hashes[variant]:
                raise ValueError(f"operator profile belongs to a different checkpoint: {output}")
            continue
        with TemporaryDirectory(dir=out) as tmp:
            report = Path(tmp) / output.name
            logged(variant+"-full-operator-profile", ["analysis.kernel_profile", "--checkpoint", checkpoint,
                                                       "--output", report])
            if load(report)["checkpoint_sha256"] != hashes[variant]:
                raise ValueError(f"profiled checkpoint changed: {checkpoint}")
            report.replace(output)


def evaluate(args):
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    aligned=load(args.vlm/"alignment-selection.json")["variant"]
    demo=load(args.vlm/"demo-selection.json")
    stages={s:load(args.vlm/f"{s}-{aligned}.json") for s in STAGES}
    comparison = load(args.vlm/"cp5-comparison.json")
    audit_path = args.data/"cp5-source-audit.json"
    audit = load(audit_path)
    if file_hash(audit_path) != comparison["source_audit_sha256"] or file_hash(args.data/"cp5-source.jsonl") != audit["sha256"]:
        raise ValueError("CP-5 source-answer inputs changed before evaluation")
    validate_cp5(stages,comparison,audit)
    if stages[demo["stage"]]["checkpoint_sha256"] != demo["sha256"]:
        raise ValueError("demo selection and measured stage differ")
    models={s:checked(info) for s,info in stages.items()}
    vision={v:checked(load(args.vision/f"{v}.json")) for v in dict.fromkeys(("b0",aligned,"deit-s16"))}
    lm_summary=list(Path("runs").glob("cp1-language-*/summary.json"))
    if len(lm_summary)!=1 or load(lm_summary[0])["checkpoint"] != FINAL_CHECKPOINT:
        raise ValueError("expected the completed 200M CP-1")
    lm=lm_summary[0].parent/FINAL_CHECKPOINT
    vision_hashes = {v:file_hash(p) for v,p in vision.items()}
    keep(out/"selection.json",dict(demo=demo, vision=vision_hashes,
         vlm={s:info["checkpoint_sha256"] for s,info in stages.items()}, lm=file_hash(lm),
         tokenizer=file_hash(args.tokenizer), internal_vlm_test=file_hash(args.data/"test.jsonl"),
         benchmark_ids=file_hash(Path("data-cache/evaluation-ids/questions.jsonl"))))
    profile_selected_vision(out, aligned, vision, vision_hashes)
    def internal(tag,track,ckpt,data):
        dst=out/f"{tag}-internal.json"
        cmd=["evaluation.internal","--track",track,"--checkpoint",ckpt,"--data",data,"--output",dst]
        if track=="multimodal":
            cmd += ["--tokenizer",args.tokenizer]
        logged(tag+"-test",cmd)
    for v,p in vision.items():
        internal(v,"vision",p,Path("data-cache/imagenet100"))
    internal("lm","language",lm,Path("data-cache/language-packed-200m"))
    logged("language-benchmarks",["evaluation.language","--inputs","data-cache/benchmark-inputs",
           "--ids","data-cache/evaluation-ids","--checkpoint",lm,"--tokenizer",args.tokenizer,
           "--output",out/"language"])
    for s,p in models.items():
        internal(s,"multimodal",p,args.data)
    for s in [*models,"smol"]:
        dest=out/("visual-"+s)
        cmd=["evaluation.visual","--data","data-cache/visual-benchmarks","--references","data-cache/lmms-eval",
             "--output",dest]
        cmd += ["--smol"] if s=="smol" else ["--checkpoint",models[s],"--tokenizer",args.tokenizer]
        logged("visual-benchmarks-"+s,cmd)
    rows = {}
    with (args.data/"val.jsonl").open() as stream:
        for row in map(json.loads, stream):
            rows.setdefault(row["task"], row)
    rule = "first manifest row per VAL task"
    previous = read_summary(out/"demo.json")
    if previous is not None:
        if previous.get("selection") != demo or previous.get("rule") != rule or previous["examples"].keys() != rows.keys():
            raise ValueError("saved demo belongs to a different checkpoint or task set")
        for task, row in rows.items():
            example = previous["examples"][task]
            if (any(example[k] != row[k] for k in ("id","prompt","image","image_sha256"))
                    or example["reference"] != row["answer"] or not isinstance(example["answer"], str)
                    or "generated_positions" not in example["stats"]):
                raise ValueError("saved demo differs from the selected VAL row")
        return
    from demo.generate import Generator
    from PIL import Image
    model=Generator(models[demo["stage"]],args.tokenizer,"cuda")
    examples={}
    for task,row in rows.items():
        with Image.open(args.data/row["image"]) as im:
            answer,stats=model.answer_with_stats(im,row["prompt"],64)
        examples[task]=dict(id=row["id"],image=row["image"],image_sha256=row["image_sha256"],
                            prompt=row["prompt"],reference=row["answer"],answer=answer,stats=stats)
    keep(out/"demo.json",dict(selection=demo,rule=rule,examples=examples))


if __name__=="__main__":
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("results/final-evaluation"))
    p.add_argument("--vision",type=Path,default=Path("results/vision-full-20261128"))
    p.add_argument("--vlm",type=Path,default=Path("results/vlm-20261128"))
    p.add_argument("--data",type=Path,default=Path("data-cache/multimodal"))
    p.add_argument("--tokenizer",type=Path,default=Path("data-cache/tokenizers-200m/super32/tokenizer.json"))
    evaluate(p.parse_args())
