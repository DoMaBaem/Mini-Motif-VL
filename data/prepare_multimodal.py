"""Write final stage manifests and verified image files from a pinned candidate index."""
import argparse
import io
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
from tokenizers import Tokenizer

from data.imagenet100 import image_hash
from data.language import file_hash
from data.mm_partition import partition
from data.mm_questions import PROTOCOL
from data.multimodal import QUOTAS


def media(root, stages, coco, reuse=None):
    records = {}
    for samples in stages.values():
        for r in samples:
            records.setdefault(r["image_sha256"],r)
    shards = defaultdict(lambda: defaultdict(dict))
    base = root/"images"
    base.mkdir()
    for digest,row in records.items():
        if reuse:
            cached = next((path for folder in (reuse / "images", reuse / "teacher-reserve/images")
                           if (path := folder / (digest+".img")).is_file()), None)
            if cached is not None:
                with Image.open(cached) as image:
                    if image_hash(image) != digest:
                        raise ValueError(f"cached image hash mismatch: {cached}")
                try:
                    os.link(cached, base / (digest+".img"))
                except OSError:
                    shutil.copyfile(cached, base / (digest+".img"))
                continue
        loc = row["locator"]
        if "shard" in loc:
            key = (loc["repo"],row["revision"],loc["shard"])
            shards[key][loc["row_group"]][loc["row"]] = digest
        else:
            original = coco/"train2017"/loc["image_path"]
            if file_hash(original)!=loc["encoded_sha256"]:
                raise ValueError(f"COCO source hash changed: {original}")
            with Image.open(original) as image:
                if image_hash(image)!=digest:
                    raise ValueError(f"COCO RGB hash mismatch: {original}")
            try:
                os.link(original, base/(digest+".img"))
            except OSError:
                shutil.copyfile(original,base/(digest+".img"))
    for (repo,rev,shard),groups in sorted(shards.items()):
        path = hf_hub_download(repo,shard,repo_type="dataset",revision=rev)
        data = pq.ParquetFile(path)
        key = "images" if "images" in data.schema_arrow.names else "image"
        for group, positions in groups.items():
            need = set(positions)
            offset = 0
            for batch in data.iter_batches(row_groups=[group], columns=[key], batch_size=16):
                for i in sorted(need.intersection(range(offset,offset+len(batch)))):
                    field = batch.column(0)[i-offset].as_py()
                    encoded = (field[0] if key=="images" else field)["bytes"]
                    digest = positions[i]
                    with Image.open(io.BytesIO(encoded)) as image:
                        if image_hash(image)!=digest:
                            raise ValueError(f"RGB mismatch: {shard}/{group}/{i}")
                    (base/(digest+".img")).write_bytes(encoded)
                    need.remove(i)
                offset += len(batch)
                if not need:
                    break
            if need:
                raise ValueError(f"source locators missing: {shard}/{group}")
        print("Materialized",shard,flush=True)
    if len(records)!=sum(1 for _ in base.iterdir()):
        raise ValueError("incomplete image corpus")


def build(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    recipe = json.loads((args.tokenizer.parent/"recipe.json").read_text())
    if (tokenizer.get_vocab_size()!=32768 or recipe["transition"]!=24576
            or recipe["sha256"]!=file_hash(args.tokenizer)):
        raise ValueError("requires verified SuperBPE32K")
    prompts = json.loads(args.caption_prompts.read_text())
    if set(prompts)!={"en","ko"} or any(not isinstance(v,str) or not v.strip() for v in prompts.values()):
        raise ValueError("provide the two fixed caption prompts")
    quotas = QUOTAS["paired"].copy()
    if args.teacher_counts:
        proposed = json.loads(args.teacher_counts.read_text())
        if set(proposed)!=set(quotas) or any(type(proposed[k])!=int or proposed[k]<v for k,v in quotas.items()):
            raise ValueError("candidate pool cannot be smaller than the final paired quotas")
        quotas = proposed
    stages = partition(args.pool,args.external,args.screening,tokenizer,prompts,quotas)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp)/"ready"
        root.mkdir()
        media(root,stages,args.coco,args.reuse_images)
        metadata = {}
        for stage, samples in stages.items():
            target = root/(stage+".jsonl")
            with target.open("w",encoding="utf8") as out:
                for r in samples:
                    out.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n")
            metadata[stage] = dict(counts=Counter(r["task"] for r in samples),
                groups=len({r["image_group"] for r in samples}), images=len({r["image_sha256"] for r in samples}),
                sha256=file_hash(target))
        report = dict(protocol_version=PROTOCOL, screening_sha256=file_hash(args.screening/"questions.jsonl"),
                      source_pool_sha256=file_hash(args.pool),seed=42,caption_prompts=prompts,tokenizer_sha256=file_hash(args.tokenizer),
                      external_sha256=file_hash(args.external/"metadata.json"),
                      source_revision=sorted({r["revision"] for rows in stages.values() for r in rows}),
                      stages=metadata)
        (root/"dataset.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        root.rename(args.output)
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("pool","external","screening","tokenizer","caption-prompts","coco","output"):
        cli.add_argument("--"+flag,type=Path,required=True)
    cli.add_argument("--reuse-images",type=Path,help="reuse checked RGB images from a prior local corpus")
    cli.add_argument("--teacher-counts",type=Path)
    build(cli.parse_args())
