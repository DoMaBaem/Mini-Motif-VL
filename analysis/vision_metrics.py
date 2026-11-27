"""Summarize a completed vision run and time its checkpoint at the approved input shape."""
import argparse
import json
import math
import statistics
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from data.language import file_hash
from models.vision import VisionClassifier
from training.candidates import from_checkpoint
from training.vision import write_json


def read(path):
    return json.loads(path.read_text())


def summarize(run, ckpt):
    spec, end = read(run/"run.json"), read(run/"summary.json")
    records = [json.loads(line) for line in (run/"metrics.jsonl").read_text().splitlines()]
    training = [r for r in records if r["event"]=="train"]
    validations = [r for r in records if r["event"]=="validation"]
    if (not training or not validations or training[-1]["step"]!=end["step"]
            or validations[-1]["step"]!=end["step"] or end["step"]!=spec["limit"]):
        raise ValueError("run or final validation incomplete")
    if ckpt["step"]!=end["step"] or ckpt["provenance"]["code"]!=spec["code"]:
        raise ValueError("checkpoint does not match completed run")
    if validations[-1]["images"]!=5000 or end["patch_tokens"]!=196*end["images_seen"]:
        raise ValueError("unexpected image counts")
    return {"run":str(run),"code_commit":spec["code"]["commit"],"pilot":spec["pilot"],
            "seed":spec["config"]["seed"],"config_sha256":spec["config_sha256"],
            "data_revision":spec["dataset"]["revision"],"split_hashes":spec["dataset"]["sha256"],
            "final_validation":validations[-1],"train_ce_last_step":training[-1]["ce"],
            "session_train_ce_mean":statistics.mean(r["ce"] for r in training),
            "mean_training_step_seconds":end["measured_training_step_seconds"]/max(1,len(training)-10),
            "summary":end,"runtime":spec["runtime"]}


@torch.inference_mode()
def profile(ckpt, backend):
    spec = ckpt["provenance"]["config"]["model"]
    if spec.get("name")=="deit_small_patch16_224":
        import timm
        model=timm.create_model(spec["name"],pretrained=False,num_classes=100)
    else:
        model=VisionClassifier(from_checkpoint(spec),42,False)
        model.encoder.post_multiplier=ckpt.get("post_multiplier",2.0)
    model.load_state_dict(ckpt["model"])
    model.cuda().eval()
    generator=torch.Generator(device="cuda").manual_seed(42)
    x=torch.randn((16,3,224,224),device="cuda",generator=generator)
    times=[]
    with sdpa_kernel(getattr(SDPBackend,backend)), torch.autocast("cuda",dtype=torch.bfloat16):
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(100):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            model(x)
            end.record()
            times.append((begin,end))
        torch.cuda.synchronize()
    ms=[a.elapsed_time(b) for a,b in times]
    return dict(scope="classification forward, synthetic resident RGB input", batch=16,
                resolution=224, warmup=20, repeats=100, latency_ms_median=statistics.median(ms),
                latency_ms_p95=sorted(ms)[math.ceil(0.95*len(ms))-1], images_per_second=16000/statistics.mean(ms),
                allocated_peak_bytes=torch.cuda.max_memory_allocated(),reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                ms=ms,backend=backend,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",action="store_true")
    args=p.parse_args()
    checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=False,mmap=True)
    summary=summarize(args.run,checkpoint)
    summary["checkpoint"]=str(args.checkpoint)
    summary["checkpoint_sha256"]=file_hash(args.checkpoint)
    if args.profile:
        summary["forward_profile"]=profile(checkpoint,summary["runtime"]["selected_backend"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output,summary)
