"""Verify a full Vision result and append its evidence to the project experiment log."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from analysis.vision_selection import measurements


def register(folder, variant, protocol, status):
    source = folder / f"{variant}.json"
    report = json.loads(source.read_text())
    verified = measurements(folder,[variant],json.loads(protocol.read_text()))[variant]
    run = Path(report["run"])
    with (run / "metrics.jsonl").open() as stream:
        validations = [r for line in stream if (r := json.loads(line))["event"] == "validation"]
    full = report["summary"]
    checkpoint = Path(report["checkpoint"])
    setup = json.loads((run / "run.json").read_text())
    scored = dict(**verified, best_val_ce=min(v["ce"] for v in validations),
                  train_ce=report["session_train_ce_mean"], last_step_ce=report["train_ce_last_step"],
                  params=full["parameters"], images_seen=full["images_seen"], run=str(run))
    # A source checkpoint is referenced by value to distinguish reruns from repeat notifications.
    text = status.read_text()
    marker = f"SHA-256 `{verified['checkpoint_sha256']}`"
    if marker not in text:
        thresholds = ", ".join("미도달" if n is None else f"{n:,}" for n in verified["tokens_at_loss"])
        last = validations[-1]
        stamp = datetime.fromisoformat(last["timestamp_utc"]).astimezone().strftime("%Y-%m-%d %H:%M %Z")
        options = f"--variant {variant} --full"
        if "validation_selection" in setup:
            selection = "hybrid" if variant == "gstar" else "axes"
            options += f" --selection {folder}/selection-{selection}.json"
        section = (f"## {stamp} — {variant.upper()} 10-epoch 본학습 완료\n\n"
                   f"- Train {full['images_seen']:,}장 노출, {verified['patch_tokens']:,} patch tokens, "
                   f"{verified['final_step']:,} step. 최종 VAL 5,000장 CE {last['ce']:.6f}, Top-1 "
                   f"{last['top1']:.2%}, 최저 정기 VAL CE {scored['best_val_ce']:.6f}. "
                   f"Tokens@Loss(4.50, 4.00) {thresholds}.\n"
                   f"- 전체 wall {full['total_training_wall_hours']:.4f}시간, peak allocated "
                   f"{full['peak_allocated_bytes']/2**30:.3f} GiB. 코드 `{report['code_commit']}`. "
                   f"`bash scripts/run_logged.sh {variant}-full .venv/bin/python -m training.vision {options}`. "
                   f"로그 `{run}/metrics.jsonl`, 체크포인트 `{checkpoint}`, {marker}. "
                   f"최종 성능과 GPU 측정 `{source}`.\n\n")
        heading = "# Experiment status\n\n"
        if not text.startswith(heading):
            raise ValueError("unexpected experiment log header")
        with NamedTemporaryFile("w",dir=status.parent,delete=False) as tmp:
            tmp.write(heading + section + text[len(heading):])
        os.chmod(tmp.name,status.stat().st_mode & 0o777)
        os.replace(tmp.name,status)
    return scored


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--variant",required=True)
    p.add_argument("--protocol",type=Path,default=Path("configs/vision/comparison_protocol.json"))
    p.add_argument("--status",type=Path,default=Path("EXPERIMENT_STATUS.md"))
    args=p.parse_args()
    print(json.dumps(register(args.results,args.variant,args.protocol,args.status),ensure_ascii=False))
