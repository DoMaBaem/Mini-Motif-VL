"""Score selected full checkpoints on the fixed internal image, text and VLM Test splits."""
import argparse
import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from evaluation.cp5_selection import STAGES
from data.imagenet100 import VisionSplit
from data.language import BUDGETS, blocks, file_hash, require_final_cp1
from evaluation.artifacts import atomic_json, read_summary
from training.targets import target_loss
from models.decoder import Decoder
from models.vision import VisionClassifier
from training.candidates import from_checkpoint
from training.vision import make_loader, validate


class BatchResults:
    """Persist completed fixed batches. Never use a row from another evaluation."""

    def __init__(self, db, provenance):
        self.db = db
        self.keys = set()
        self.digest = hashlib.sha256()
        db.execute("create table if not exists setup (id integer primary key, value text)")
        db.execute("create table if not exists batches (id text primary key, value text not null)")
        settings = json.dumps(provenance, sort_keys=True)
        db.execute("insert or ignore into setup values (1,?)", (settings,))
        if db.execute("select value from setup where id=1").fetchone()[0] != settings:
            raise ValueError("incompatible internal Test provenance")
        db.commit()

    def get(self, key, fn):
        if key in self.keys:
            raise ValueError("duplicate internal Test batch")
        hit = self.db.execute("select value from batches where id=?", (key,)).fetchone()
        if hit is None:
            value = fn()
            blob = json.dumps(value, allow_nan=False, sort_keys=True)
            with self.db:
                self.db.execute("insert into batches values (?,?)", (key, blob))
        else:
            blob = hit[0]
            value = json.loads(blob)
        self.keys.add(key)
        self.digest.update(json.dumps([key, blob]).encode() + b"\n")
        return value

    def evidence(self):
        n = self.db.execute("select count(*) from batches").fetchone()[0]
        if n != len(self.keys):
            raise ValueError("unexpected batches outside the fixed internal Test")
        return {"batches": n, "responses_sha256": self.digest.hexdigest()}


def measured(cache, key, calculate):
    return calculate() if cache is None else cache.get(key, calculate)


def ce_metrics(sums):
    by_group = {k: {"ce": loss/n, "targets":n} for k,(loss,n) in sums.items()}
    return sum(loss for loss,n in sums.values()) / sum(n for loss,n in sums.values()), by_group


class VisionTest(VisionSplit):
    allowed_splits = ("test",)


def vision(args, saved, device, cache=None):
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
        ce_sum = correct = count = 0
        for i, batch in enumerate(make_loader(data, 16, 2, 0)):
            vals = measured(cache, str(i), lambda: validate(model, [batch], device))
            if vals["images"] != len(batch[1]):
                raise ValueError("internal Vision batch denominator changed")
            count += vals["images"]
            ce_sum += vals["ce"] * vals["images"]
            correct += round(vals["top1"] * vals["images"])
        result = {"ce": ce_sum/count, "top1": correct/count, "images": count}
    if result["images"] != 5000:
        raise ValueError("incomplete ImageNet-100 Test")
    return {"data_sha256": data.provenance["sha256"]["test"], "metrics":result}


@torch.inference_mode()
def language(args, saved, device, cache=None):
    from training.language import Packed
    require_final_cp1(saved)
    meta = json.loads((args.data/"dataset.json").read_text())
    if saved["provenance"]["data"] != meta:
        raise ValueError("language packing metadata differ")
    model = Decoder()
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    source = Packed(args.data, "test", meta)
    sums = defaultdict(lambda: [0.0, 0])
    for block in blocks(BUDGETS["test"], 42):
        lang, start, end = block
        def calculate():
            ids = source.sample(block, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(model.embedding(ids))
                ce, n = target_loss(logits, ids)
            return [ce.item(), n.item()]
        loss, n = measured(cache, f"{lang}/{start}/{end}", calculate)
        if n != end-start:
            raise ValueError("internal Language block denominator changed")
        sums[lang][0] += loss
        sums[lang][1] += n
    ce, by_language = ce_metrics(sums)
    result = {"ce": ce, "task_ce": ce, "by_language": by_language}
    counts = tuple(result["by_language"][lang]["targets"] for lang in ("ko","en"))
    if counts != BUDGETS["test"]:
        raise ValueError(f"incomplete internal text Test: {counts}")
    return {"data_sha256": {lang:meta["files"]["test-"+lang+".bin"] for lang in ("ko","en")}, "metrics":result}


@torch.inference_mode()
def multimodal(args, saved, device, cache=None):
    from tokenizers import Tokenizer
    from data.multimodal import Samples
    from models.vision import VisionEncoder
    from models.vlm import Student
    from training.config import VISION_VARIANTS
    stage = saved["stage"]
    if (stage not in STAGES or not saved["complete"]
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
    model.to(device).eval()
    sums = defaultdict(lambda: [0.0, 0])
    for i,row in enumerate(data.rows):
        def calculate():
            image, before, after, labels = data.batch(i, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(image, before, after)
                ce, n = target_loss(logits, labels)
            return [ce.item(), n.item()]
        loss, n = measured(cache, row["id"], calculate)
        if n != data.lengths[i]:
            raise ValueError("internal VLM target denominator changed")
        sums[row["task"]][0] += loss
        sums[row["task"]][1] += n
    ce, by_task = ce_metrics(sums)
    result = {"ce":ce, "task_ce":ce, "by_task":by_task}
    return {"samples":len(data.rows), "data_sha256":data.digest, "metrics":result}


def score(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing = read_summary(args.output)
    db_path = args.output.with_suffix(".sqlite")
    if existing is not None and not db_path.exists():
        raise ValueError("internal Test report lacks a batch database to verify")
    device = torch.device("cuda")
    split_hash = ({lang: file_hash(args.data/f"test-{lang}.bin") for lang in ("ko","en")}
                  if args.track == "language" else file_hash(args.data/"test.jsonl"))
    provenance = dict(track=args.track, split="test", checkpoint=str(args.checkpoint),
                      checkpoint_sha256=file_hash(args.checkpoint), torch=str(torch.__version__),
                      gpu=torch.cuda.get_device_name(), seed=42, data_sha256=split_hash,
                      manifest_sha256=file_hash(args.data/"dataset.json"), evaluator_sha256=file_hash(Path(__file__)),
                      tokenizer_sha256=file_hash(args.tokenizer) if args.tokenizer else None)
    if existing is not None and any(existing.get(key) != value for key,value in provenance.items()):
        raise ValueError("internal Test summary provenance changed")
    saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    with closing(sqlite3.connect(db_path)) as db:
        cache = BatchResults(db, provenance)
        result = {"vision":vision,"language":language,"multimodal":multimodal}[args.track](args,saved,device,cache)
        if result["data_sha256"] != split_hash:
            raise ValueError("internal Test files differ from recorded data")
        report = {**provenance, **result, "evidence":cache.evidence()}
    if existing is not None and existing != report:
        raise ValueError("internal Test report disagrees with its stored batches")
    if existing is None:
        atomic_json(args.output, report)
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
