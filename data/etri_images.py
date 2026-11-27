"""Cache original COCO train2017 images for the ETRI Korean instruction examples."""
import argparse
import hashlib
import io
import json
import os
import random
import re
import sqlite3
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from PIL import Image

from data.imagenet100 import image_hash

REPO = "etri-vilab/Ko-LLaVA-Instruct-150K"
REVISION = "4c0bdb2f3172a7fe4b458510ffd91accb2ed779b"
BUCKET = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"
LOCAL = threading.local()


def candidates():
    path = hf_hub_download(REPO, "ko_llava_instruct_150k.json", revision=REVISION, repo_type="dataset")
    groups = defaultdict(list)
    with open(path, encoding="utf8") as src:
        for index, row in enumerate(json.load(src)):
            image = row.get("image", "")
            turns = row.get("conversations", [])
            if (not re.fullmatch(r"[0-9]{12}\.jpg", image) or len(turns) < 2 or turns[0]["from"] != "human"
                    or turns[1]["from"] != "gpt"):
                continue
            prompt = turns[0]["value"].replace("<image>", "").strip()
            answer = turns[1]["value"].strip()
            if prompt and answer:
                groups[image].append(dict(id=f"etri:{index}", annotation_id=row["id"], image=image,
                                          prompt=prompt, answer=answer))
    return groups


def fetch(name, folder):
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
    target = folder / name
    for attempt in range(5):
        try:
            response = LOCAL.http.get(BUCKET + name, timeout=(10, 45))
            response.raise_for_status()
            data = response.content
            if response.status_code != 200:
                raise ValueError(f"unexpected partial COCO response for {name}")
            with Image.open(io.BytesIO(data)) as image:
                digest = image_hash(image)
            with tempfile.NamedTemporaryFile(dir=folder, prefix=".download-", delete=False) as tmp:
                tmp.write(data)
                partial = tmp.name
            os.replace(partial, target)
            return name, hashlib.sha256(data).hexdigest(), digest, response.headers.get("ETag"), len(data)
        except (requests.RequestException, OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def cache(output, count, workers):
    groups = candidates()
    names = sorted(groups)
    random.Random("42:etri-vilab/Ko-LLaVA-Instruct-150K:images").shuffle(names)
    if not 0 < count <= len(names):
        raise ValueError("requested image count outside source pool")
    folder = output / "train2017"
    folder.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(output / "images.sqlite") as db:
        db.execute("create table if not exists images(name text primary key, sha256 text, rgb_sha256 text, etag text, bytes integer)")
        cached = {name:n for name,n in db.execute("select name,bytes from images")}
        pending = [name for name in names[:count] if name not in cached or not (folder/name).is_file()
                   or (folder/name).stat().st_size != cached[name]]
        print(f"ETRI available groups {len(groups)}, requested cache {count}, remaining {len(pending)}", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(lambda name: fetch(name, folder), pending), 1):
                db.execute("insert or replace into images values(?,?,?,?,?)", row)
                if i % 100 == 0:
                    db.commit()
                    print(f"COCO train2017 {count-len(pending)+i}/{count} cached", flush=True)
        db.commit()
    print(f"Cached requested {count} original images; experiment split assignment is a separate step.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--count", type=int, required=True)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    cache(args.output, args.count, args.workers)
