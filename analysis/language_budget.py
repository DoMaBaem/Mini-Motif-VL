"""Audit the CP-1 training schedule and project wall time from a saved decoder timing probe."""
import argparse
import json
from pathlib import Path

from data.language import BUDGETS, CHECKPOINT_TARGETS, TRAIN_TARGETS, VALIDATION_INTERVAL, file_hash, training_blocks
from training.config import TrainingConfig
from training.vision import learning_rate


def audit(timing):
    cfg = TrainingConfig(microbatch=1,accumulation=16)
    rows = training_blocks()
    steps = len(rows)//cfg.accumulation
    by_language = {"ko":0,"en":0}
    checkpoints, validations = [], []
    for step in range(1,steps+1):
        for lang,start,end in rows[(step-1)*cfg.accumulation:step*cfg.accumulation]:
            by_language[lang] += end-start
        targets = sum(by_language.values())
        if targets in CHECKPOINT_TARGETS:
            checkpoints.append(dict(step=step,target_tokens=targets,by_language=dict(by_language),
                                    lr=learning_rate(step,steps,cfg),scheduled_val=targets % VALIDATION_INTERVAL==0))
        if targets % VALIDATION_INTERVAL == 0:
            validations.append(targets)
    if [r["target_tokens"] for r in checkpoints] != list(CHECKPOINT_TARGETS) or len(validations)!=20:
        raise ValueError("incomplete schedule")
    measured=json.loads(timing.read_text())
    train_hours=TRAIN_TARGETS/measured["train_target_tokens_per_second"]/3600
    val_hours=len(validations)*sum(BUDGETS["val"])/measured["validation_target_tokens_per_second"]/3600
    return dict(scope="Schedule audit and extrapolation from the prior disposable synthetic GPU timing probe.",
                train_target_tokens=TRAIN_TARGETS, budgets=BUDGETS, sequences=len(rows),optimizer_steps=steps,
                warmup_steps=round(steps*cfg.warmup_fraction),lr_first=learning_rate(1,steps,cfg),
                lr_peak=cfg.peak_lr,lr_final=learning_rate(steps,steps,cfg),checkpoints=checkpoints,
                validation_targets=validations,timing_source=str(timing),timing_source_sha256=file_hash(timing),
                estimated_training_hours=train_hours,estimated_validation_hours=val_hours,
                estimated_total_hours=train_hours+val_hours,provisional_budget_hours=40)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--timing",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    report=audit(args.timing)
    with args.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(report,indent=2),flush=True)
