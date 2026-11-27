"""Collect held-out benchmark input text for leakage filtering, without predictions."""
import argparse
import csv
import json
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, HfFileSystem

from data.language import file_hash

REVISIONS = {
    "skt/kobest_v1": "a5ea15e3ac77ed694b79f6204eb31889a2ba989f",
    "HAERAE-HUB/KMMLU": "d61b3f19e552c576bf5960dd24289763edc36a88",
    "lmms-lab/DocVQA": "539088ef8a8ada01ac8e2e6d4e372586748a265e",
    "NCSOFT/K-MMBench": "03d682e76405292ac5194b6289feb85ef5c4d98b",
}


def normalize(text):
    return " ".join(unicodedata.normalize("NFC",text).casefold().split())


def fetch(url, destination):
    if destination.exists():
        return destination
    partial = destination.with_suffix(".part")
    for attempt in range(4):
        try:
            with requests.get(url,stream=True,timeout=(10,60)) as r:
                r.raise_for_status()
                with partial.open("wb") as out:
                    for block in r.iter_content(1024*1024):
                        out.write(block)
            partial.replace(destination)
            return destination
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def collect(output):
    output.mkdir(parents=True,exist_ok=True)
    cache=output/"sources"
    cache.mkdir(exist_ok=True)
    phrases=set()
    metadata={}
    def remember(value):
        value=normalize(value)
        if value:
            phrases.add(value)
    def source(repo,path):
        return fetch(f"https://huggingface.co/datasets/{repo}/resolve/{REVISIONS[repo]}/{quote(path)}",
                     cache/(repo.replace("/","_")+"-"+Path(path).name+"-"+Path(path).parent.name))
    repo="skt/kobest_v1"
    for task,fields in {"boolq":("question","paragraph"),"copa":("premise",),"wic":("context_1","context_2"),
                        "hellaswag":("context",),"sentineg":("sentence",)}.items():
        path=source(repo,task+"/test.jsonl")
        with path.open(encoding="utf-8") as src:
            count=0
            for line in src:
                row=json.loads(line)
                for key in fields:
                    remember(row[key])
                count+=1
        metadata["KoBEST/"+task]={"rows":count,"sha256":file_hash(path)}
    print("KoBEST inputs indexed",flush=True)
    repo="HAERAE-HUB/KMMLU"
    files=[p for p in HfApi().list_repo_files(repo,repo_type="dataset",revision=REVISIONS[repo])
           if re.fullmatch(r"data/[^/]+-test\.csv",p)]
    if len(files)!=45:
        raise ValueError("expected 45 KMMLU subjects")
    for file in files:
        path=source(repo,file)
        with path.open(encoding="utf-8-sig",newline="") as src:
            count=0
            for row in csv.DictReader(src):
                remember(row["question"])
                count+=1
        metadata["KMMLU/"+file]={"rows":count,"sha256":file_hash(path)}
    print("KMMLU inputs indexed",flush=True)
    url="https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json"
    path=fetch(url,cache/"TextVQA_0.5.1_val.json")
    questions=json.loads(path.read_bytes())["data"]
    for row in questions:
        remember(row["question"])
    metadata["TextVQA"]={"url":url,"sha256":file_hash(path),"rows":len(questions)}
    fs=HfFileSystem()
    for repo,pattern in [("lmms-lab/DocVQA","DocVQA/validation-*.parquet"),
                         ("NCSOFT/K-MMBench","data/dev-*.parquet")]:
        root=f"datasets/{repo}@{REVISIONS[repo]}"
        paths=sorted(fs.glob(root+"/"+pattern))
        if not paths:
            raise ValueError(f"no evaluation files for {repo}")
        for path in paths:
            with fs.open(path,"rb",block_size=1024*1024) as stream:
                table=pq.ParquetFile(stream)
                count=0
                for batch in table.iter_batches(columns=["question"]):
                    for question in batch.column(0).to_pylist():
                        remember(question)
                        count+=1
            metadata[path]={"rows":count}
        print(repo,"inputs indexed",flush=True)
    tmp=output/"questions.tmp"
    with tmp.open("w",encoding="utf-8") as out:
        for s in sorted(phrases):
            out.write(json.dumps(s,ensure_ascii=False)+"\n")
    tmp.replace(output/"questions.jsonl")
    meta=dict(revisions=REVISIONS,inputs=metadata,normalized_phrases=len(phrases),
              sha256=file_hash(output/"questions.jsonl"))
    (output/"metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")
    print("Unique normalized benchmark inputs:",len(phrases),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    collect(cli.parse_args().output)
