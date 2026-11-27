"""Index pinned multimodal training sources by decoded RGB and original group."""
import argparse
import io
import json
import random
import re
import sqlite3
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from data.etri_images import REPO as ETRI, REVISION as ETRI_REV, candidates
from data.imagenet100 import image_hash
from data.language import file_hash

CAPTIONS = "kms7530/ko-coco-bal"
CAPTION_REV = "59be0b68845f315abc2e443a2cdf73326d20ce9e"
CAULDRON = "HuggingFaceM4/the_cauldron"
CAULDRON_REV = "847a98a779b1652d65111daf20c972dfcd333605"
SOURCES = {"captions": (CAPTIONS,CAPTION_REV,"data"), **{k:(CAULDRON,CAULDRON_REV,k) for k in ("vqav2","textvqa","docvqa")}}


def nfc(value):
    return unicodedata.normalize("NFC", value)


def canonical_group(path, digest):
    stem = Path(path or "").stem
    match = re.fullmatch(r"(?:COCO_(?:train|val|test)20(?:14|15|17)_)?([0-9]{12})", stem)
    if match and (stem.startswith("COCO_") or len(stem) == 12):
        return f"coco:{int(match[1])}"
    return "rgb:" + digest


def schema(db):
    db.executescript("""
        create table if not exists examples(
            source_key text primary key, corpus text not null, revision text not null,
            group_id text not null, rgb text not null, locator text not null, annotations text not null);
        create index if not exists example_group on examples(group_id);
        create index if not exists example_rgb on examples(rgb);
        create table if not exists shards(
            corpus text, revision text, name text, digest text, seen integer, indexed integer,
            primary key(corpus,revision,name));
    """)


def store(db, key, corpus, rev, group, digest, locator, annotations):
    db.execute("insert into examples values(?,?,?,?,?,?,?)",
               (key,corpus,rev,group,digest,json.dumps(locator),json.dumps(annotations,ensure_ascii=False)))


def parquet(db, corpus, budget):
    repo,rev,config = SOURCES[corpus]
    files = sorted(f for f in HfApi().list_repo_files(repo,revision=rev,repo_type="dataset")
                   if f.startswith(config+"/train-") and f.endswith(".parquet"))
    random.Random(f"42:{repo}:{config}:shards").shuffle(files)
    count = db.execute("select count(*) from examples where corpus=? and revision=?", (corpus,rev)).fetchone()[0]
    for name in files:
        if count >= budget:
            break
        if db.execute("select 1 from shards where corpus=? and revision=? and name=?", (corpus,rev,name)).fetchone():
            continue
        path = hf_hub_download(repo,name,revision=rev,repo_type="dataset")
        table = pq.ParquetFile(path)
        indexed = 0
        with db:
            for group_no in range(table.num_row_groups):
                offset = 0
                columns = ["image","id","captions_ko","captions_en"] if corpus=="captions" else ["images","texts"]
                for batch in table.iter_batches(row_groups=[group_no], columns=columns, batch_size=8):
                    for i,r in enumerate(batch.to_pylist(), offset):
                        if corpus == "captions":
                            image = r["image"]
                            annotations = {lang:[nfc(x) for x in r[f"captions_{lang}"] if x and x.strip()] for lang in ("en","ko")}
                            if not any(annotations.values()):
                                continue
                        else:
                            if len(r["images"])!=1:
                                continue
                            image = r["images"][0]
                            annotations = [dict(prompt=nfc(t["user"]),answer=nfc(t["assistant"]),source=t.get("source"),
                                                annotation_index=j) for j,t in enumerate(r["texts"])
                                           if t.get("user") and t["user"].strip() and t.get("assistant") and t["assistant"].strip()]
                            if not annotations:
                                continue
                        if not image or not image["bytes"]:
                            continue
                        with Image.open(io.BytesIO(image["bytes"])) as img:
                            digest = image_hash(img)
                        group = f"coco:{int(r['id'])}" if corpus=="captions" else canonical_group(image.get("path"),digest)
                        locator = dict(repo=repo,shard=name,row_group=group_no,row=i,image_path=image.get("path"))
                        key = f"{corpus}:{name}:{group_no}:{i}"
                        store(db,key,corpus,rev,group,digest,locator,annotations)
                        indexed+=1
                    offset += batch.num_rows
            db.execute("insert into shards values(?,?,?,?,?,?)", (corpus,rev,name,file_hash(Path(path)),table.metadata.num_rows,indexed))
        count += indexed
        print(corpus, name, "indexed", indexed, "cumulative", count, flush=True)
    if count < budget:
        raise ValueError(f"{corpus}: available pool size {count} is below {budget}")


def etri(db, cache):
    groups = candidates()
    with sqlite3.connect(cache/"images.sqlite") as src, db:
        for image, encoded_sha, rgb in src.execute("select name,sha256,rgb_sha256 from images order by name"):
            key = "etri:"+image
            if db.execute("select 1 from examples where source_key=?", (key,)).fetchone():
                continue
            annotations = [dict(prompt=nfc(r["prompt"]),answer=nfc(r["answer"]),id=r["id"],annotation_id=r["annotation_id"])
                           for r in groups[image]]
            store(db,key,"etri",ETRI_REV,canonical_group(image,rgb),rgb,
                  dict(repo=ETRI,image_path=image,encoded_sha256=encoded_sha),annotations)
    print("ETRI indexed", db.execute("select count(*) from examples where corpus='etri'").fetchone()[0], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--database", type=Path, required=True)
    cli.add_argument("--corpus", choices=(*SOURCES, "etri"), required=True)
    cli.add_argument("--minimum-groups", type=int)
    cli.add_argument("--coco-cache", type=Path)
    args = cli.parse_args()
    if args.corpus == "etri" and not args.coco_cache:
        cli.error("ETRI requires the original COCO cache")
    if args.corpus != "etri" and (not args.minimum_groups or args.minimum_groups < 1):
        cli.error("specify the minimum source row count to stage")
    args.database.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(args.database, timeout=60) as db:
        schema(db)
        if args.corpus == "etri":
            etri(db,args.coco_cache)
        else:
            parquet(db,args.corpus,args.minimum_groups)
