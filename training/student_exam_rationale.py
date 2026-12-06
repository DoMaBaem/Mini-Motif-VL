"""Train and compare C4 exam adapters on the paired answer-and-explanation release."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch
import yaml

from analysis.csat_comparison import verified_score
from analysis.csat_rationale import audit
from data.language import file_hash
from evaluation.artifacts import atomic_json
from evaluation.csat_student_rationale import evaluate_paired
from training.exam_rationale import ARCHIVE_SHA, GENERATION_LIMIT, attach_release
from training.exam_sft import (DEFAULT_CONFIG, exclusive_run, load_model, open_split, restore_adapter,
                               run_training, selection_key)


def run(args):
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    cfg["evaluation"]["max_new_tokens"] = GENERATION_LIMIT
    device = torch.device("cuda")
    model, tok = load_model(args.checkpoint,args.tokenizer,cfg,device)
    def paired(split):
        ds = open_split(args.data,split,tok,cfg["dataset"])
        attach_release(ds,args.archive,split)
        return ds
    train, val = paired("train"), paired("val")
    signature = dict(model="C4 CP-5 Full SFT",archive=ARCHIVE_SHA,base=file_hash(args.checkpoint),
                     config=file_hash(DEFAULT_CONFIG),tokenizer=file_hash(args.tokenizer),
                     sources={p:file_hash(Path(p)) for p in ("training/student_exam_rationale.py",
                     "evaluation/csat_student_rationale.py","training/exam_sft.py","training/exam_rationale.py","data/csat.py")},
                     seed=cfg["train"]["seed"],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    sel=run_training(model,train,val,device,cfg,args.run,signature,resume=(args.run/"run.json").exists())
    prior=json.loads((args.prior/"selection.json").read_text())
    if sel["actual_train_items"]!=1170 or sel["optimizer_updates"]!=74 or sel["target_tokens"]!=sum(train.valid_target_count(i) for i in range(len(train))):
        raise ValueError("C4 budget mismatch")
    for step,m in sel["validation"].items():
        verified=verified_score(args.run/"val"/f"step-{step}.json",val.rows,val.digest)
        if verified["subject_macro_accuracy_pct"]!=m["subject_macro_accuracy_pct"]:
            raise ValueError("C4 Val evidence mismatch")
    test=paired("test")
    with ZipFile(args.archive) as z:
        refs={r["id"]:r["rationale"] for r in map(json.loads,z.read("dataset/test.jsonl").splitlines())}
    results=[]
    hashes=[]
    for key, folder, selection in (("test",args.run,sel),("control-test",args.prior,prior)):
        statefile=folder/"latest.pt"
        if file_hash(statefile)!=selection["checkpoint_sha256"]:
            raise ValueError("C4 training checkpoint hash mismatch")
        state=torch.load(statefile,map_location="cpu",weights_only=False)
        best=min(state["validation"],key=lambda i:selection_key(i,state["validation"][i]))
        if state["step"]!=74 or best!=selection["selected_step"] or state["best_step"]!=best:
            raise ValueError("C4 selection mismatch")
        adapter_path=folder/"adapters"/f"step-{best}.pt"
        saved=torch.load(adapter_path,map_location="cpu",weights_only=False)
        if saved["step"]!=best or saved["setup"]!=state["setup"] or any(not torch.equal(v,saved["adapter"][k]) for k,v in state["best_adapter"].items()):
            raise ValueError("C4 adapter mismatch")
        hashes.append(file_hash(adapter_path))
        output=args.run/f"{key}.json"
        if not output.exists():
            restore_adapter(model,saved["adapter"])
            evaluate_paired(model,test,device,cfg["evaluation"],output,False)
        results.append(audit(output,test,refs))
    (new,b),(control,a)=results
    original=verified_score(args.prior/"test/selected.json",test.rows,test.digest)
    extra = {}
    if sel["selected_step"] == 0:
        final_path = args.run / "trained-final-test.json"
        if not final_path.exists():
            saved = torch.load(args.run/"adapters/step-74.pt",map_location="cpu",weights_only=False)
            restore_adapter(model,saved["adapter"])
            evaluate_paired(model,test,device,cfg["evaluation"],final_path,False)
        extra["trained_final"], _ = audit(final_path,test,refs)
    atomic_json(args.output,dict(**extra,model={**signature,"target_tokens":sel["target_tokens"]},selected=sel["selected_step"],
        adapter_sha256=hashes[0],prior_adapter_sha256=hashes[1],train_seconds=sel["train_seconds"],val_seconds=sel["validation_seconds"],
        peak_bytes=round(sel["peak_allocated_vram_gib"]*2**30),validation=sel["validation"],original_answer_only=original,
        answer_only_same_prompt=control,answer_and_rationale=new,newly_correct=sum(not x["correct"] and y["correct"] for x,y in zip(a,b)),
        lost_correct=sum(x["correct"] and not y["correct"] for x,y in zip(a,b))))
    print("Verified C4",args.output,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,default=Path("data-cache/tokenizers-200m/super32/tokenizer.json"))
    p.add_argument("--data",type=Path,default=Path("data-cache/csat-2022-2026"))
    p.add_argument("--archive",type=Path,default=Path("data-cache/csat_vlm_answer_and_rationale_1950.zip"))
    p.add_argument("--prior",type=Path,default=Path("runs/csat-c4-seed42"))
    p.add_argument("--run",type=Path,default=Path("runs/csat-rationale-20261207/c4"))
    p.add_argument("--output",type=Path,default=Path("results/csat-rationale-20261207/c4.json"))
    args=p.parse_args()
    with exclusive_run(args.run):
        run(args)
