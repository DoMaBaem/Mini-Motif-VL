"""Score selected full checkpoints on the fixed internal image, text and VLM Test splits."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from data.imagenet100 import VisionSplit
from data.language import BUDGETS, file_hash
from models.decoder import Decoder
from models.vision import VisionClassifier
from training.candidates import from_checkpoint
from training.vision import make_loader, validate


class VisionTest(VisionSplit):
    allowed_splits = ("test",)


def vision(args, saved, device):
    setup = saved["provenance"]
    if saved["step"] != saved["full_steps"] or saved["full_steps"] != 18750:
        raise ValueError("ImageNet-100 Test requires a complete 10-epoch vision checkpoint")
    data = VisionTest(args.data, "test", 224)
    if data.provenance != setup["dataset"]:
        raise ValueError("checkpoint and ImageNet-100 split metadata differ")
    spec = setup["config"]["model"]
    if spec.get("name") == "deit_small_patch16_224":
        import timm
        if spec["pretrained"] or timm.__version__ != spec["timm"]:
            raise ValueError("DeiT control configuration changed")
        model = timm.create_model(spec["name"], pretrained=False, num_classes=100)
    else:
        model = VisionClassifier(from_checkpoint(spec), 42, False)
        model.encoder.post_multiplier = saved["post_multiplier"]
    model.load_state_dict(saved["model"])
    model.to(device)
    with sdpa_kernel(getattr(SDPBackend, setup["runtime"]["selected_backend"])):
        result = validate(model, make_loader(data, 16, 2, 0), device)
    if result["images"] != 5000:
        raise ValueError("incomplete ImageNet-100 Test")
    return {"data_sha256": data.provenance["sha256"]["test"], "metrics":result}


def language(args, saved, device):
    from training.language import Packed, evaluate
    if saved["targets"] != 100_000_000 or saved["step"] != saved["provenance"]["steps"]:
        raise ValueError("internal language Test requires the completed 100M CP-1")
    meta = json.loads((args.data/"dataset.json").read_text())
    if saved["provenance"]["data"] != meta:
        raise ValueError("language packing metadata differ")
    model = Decoder()
    model.load_state_dict(saved["model"])
    result = evaluate(model.to(device), Packed(args.data,"test",meta), "test", device)
    counts = tuple(result["by_language"][lang]["targets"] for lang in ("ko","en"))
    if counts != BUDGETS["test"]:
        raise ValueError(f"incomplete internal text Test: {counts}")
    return {"data_sha256": {lang:meta["files"]["test-"+lang+".bin"] for lang in ("ko","en")}, "metrics":result}


def multimodal(args, saved, device):
    from tokenizers import Tokenizer
    from data.multimodal import Samples
    from models.vision import VisionEncoder
    from models.vlm import Student
    from training.config import VISION_VARIANTS
    from training.multimodal import evaluate
    stage = saved["stage"]
    if (stage not in ("joint","sft","extra_sft","kd") or not saved["complete"]
            or saved["tokenizer"] != file_hash(args.tokenizer)):
        raise ValueError("internal VLM Test requires completed CP-3/4/5 and its matching tokenizer")
    meta = json.loads((args.data/"dataset.json").read_text())
    data = Samples(args.data, stage, "test", Tokenizer.from_file(str(args.tokenizer)))
    if (len(data.rows) != 1000 or data.digest != meta["stages"]["test"]["sha256"]
            or saved["info"]["val"] != meta["stages"]["val"]["sha256"]
            or meta["tokenizer_sha256"] != saved["tokenizer"]):
        raise ValueError("common internal VLM split or tokenizer changed")
    cfg = from_checkpoint(saved["vision_config"]) if "vision_config" in saved else VISION_VARIANTS[saved["variant"]]
    model = Student(VisionEncoder(cfg,42,False),Decoder())
    model.vision.post_multiplier = saved["post_multiplier"]
    model.load_state_dict(saved["model"])
    result = evaluate(model.to(device),data,device)
    return {"samples":len(data.rows), "data_sha256":data.digest, "metrics":result}


def score(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    device = torch.device("cuda")
    result = {"vision":vision,"language":language,"multimodal":multimodal}[args.track](args,saved,device)
    report = dict(track=args.track, split="test", checkpoint=str(args.checkpoint), checkpoint_sha256=file_hash(args.checkpoint),
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), seed=42, **result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--track", choices=("vision","language","multimodal"), required=True)
    for flag in ("checkpoint","data","output"):
        cli.add_argument("--"+flag,type=Path,required=True)
    cli.add_argument("--tokenizer",type=Path)
    args = cli.parse_args()
    if args.track=="multimodal" and not args.tokenizer:
        cli.error("VLM evaluation requires the matching --tokenizer")
    score(args)
