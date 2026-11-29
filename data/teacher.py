"""Cache Qwen3-VL responses and materialize paired CP-5 manifests after review."""
import argparse
import hashlib
import json
import random
import sqlite3
import time
import unicodedata
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from data.imagenet100 import image_hash
from data.language import file_hash
from data.multimodal import QUOTAS

MODEL="Qwen/Qwen3-VL-2B-Instruct"
REVISION="89644892e4d85e24eaac8bacfd4f463576704203"
MODES=("freeform","ocr","count","choice")


def normalized(text):
    return " ".join(unicodedata.normalize("NFC",text).casefold().split())


def read_rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def eligible(root, path):
    source=read_rows(path)
    invalid_ids=set()
    invalid_pairs=set()
    heldout=set()
    for split in ("sft","val","test"):
        for row in read_rows(root/(split+".jsonl")):
            invalid_ids.add(row["id"])
            invalid_pairs.add((row["image_sha256"], normalized(row["prompt"])))
            if split!="sft":
                heldout.update((("rgb",row["image_sha256"]),("group",row["image_group"])))
    for row in source:
        key=(row["image_sha256"],normalized(row["prompt"]))
        if (row["id"] in invalid_ids or key in invalid_pairs or
            ("rgb",row["image_sha256"]) in heldout or ("group",row["image_group"]) in heldout):
            raise ValueError("candidate question duplicates another question or overlaps evaluation")
        if row["task"] not in QUOTAS["paired"] or row["review_mode"] not in MODES or not row["revision"]:
            raise ValueError("invalid task, provenance or review mode")
        invalid_ids.add(row["id"])
        invalid_pairs.add(key)
    random.Random(42).shuffle(source)
    return source


class Teacher:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor=AutoProcessor.from_pretrained(MODEL,revision=REVISION)
        self.model=Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL,revision=REVISION,dtype=torch.bfloat16,attn_implementation="sdpa"
        ).cuda().eval().requires_grad_(False)
        self.stops=self.model.generation_config.eos_token_id
        if isinstance(self.stops,int):
            self.stops=[self.stops]

    def answer(self,image,prompt):
        import torch
        contents=[{"type":"image","image":image},{"type":"text","text":prompt}]
        with torch.inference_mode():
            inputs=self.processor.apply_chat_template([{"role":"user","content":contents}],tokenize=True,
                add_generation_prompt=True,return_dict=True,return_tensors="pt").to("cuda")
            generated=self.model.generate(**inputs,do_sample=False,num_beams=1,max_new_tokens=64)
            tokens=generated[:,inputs["input_ids"].shape[1]:]
            text=self.processor.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
            ended=int(tokens[0,-1]) in self.stops
        return text,len(tokens[0]),ended


def review_status(row,text,complete):
    if not text.strip() or not complete:
        return "rejected"
    if row["review_mode"]=="freeform":
        return "needs_human"
    return "accepted" if normalized(row["answer"])==normalized(text) else "rejected"


def generate(root,source,cache):
    import torch
    import transformers
    rows=eligible(root,source)
    cache.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(cache)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS responses (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS run (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        metadata={"source":file_hash(source),"model":MODEL,"revision":REVISION,"max_new_tokens":64,
                  "precision":"bfloat16","transformers":transformers.__version__,"torch":str(torch.__version__),
                  "gpu":torch.cuda.get_device_name(),"generation":"greedy"}
        serial=json.dumps(metadata,sort_keys=True)
        existing=db.execute("SELECT value FROM run WHERE key='settings'").fetchone()
        if existing and existing[0]!=serial:
            raise ValueError("teacher cache provenance mismatch")
        db.execute("INSERT OR IGNORE INTO run VALUES ('settings',?)",(serial,))
        db.commit()
        teacher=None
        for i,row in enumerate(rows,1):
            if db.execute("SELECT 1 FROM responses WHERE id=?",(row["id"],)).fetchone():
                continue
            if teacher is None:
                teacher=Teacher()
            instruction="간결한 정답만 답하세요." if row["task"]=="ko_vqa" else "Answer concisely."
            prompt=row["prompt"]+"\n"+instruction
            tick=time.perf_counter()
            with Image.open(root/row["image"]) as image:
                if image_hash(image)!=row["image_sha256"]:
                    raise ValueError("source image hash mismatch")
                text,n,ended=teacher.answer(image.convert("RGB"),prompt)
            status=review_status(row,text,ended)
            item=dict(row,teacher_revision=REVISION,teacher_model=MODEL,teacher_prompt=prompt,
                      teacher_answer=text,teacher_tokens=n,review=status,seconds=time.perf_counter()-tick,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated())
            # A review remains valid only for this exact image, question and generated response.
            item["review_key"]=hashlib.sha256(json.dumps(item,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            with db:
                db.execute("INSERT INTO responses VALUES (?,?)",(row["id"],json.dumps(item,ensure_ascii=False)))
            print(f"{i}/{len(rows)} id={row['id']} review={status} generated_tokens={n}",flush=True)


def reviewed(root,source,cache,reviews,quotas):
    rows=eligible(root,source)
    humans={}
    if reviews:
        for verdict in read_rows(reviews):
            key=verdict["review_key"]
            if key in humans or verdict["decision"] not in ("accepted","rejected") or not verdict["reviewer"].strip():
                raise ValueError("invalid or repeated human review")
            humans[key]=verdict
    counts=Counter()
    result=[]
    with closing(sqlite3.connect(f"{cache.resolve().as_uri()}?mode=ro",uri=True)) as db:
        metadata=json.loads(db.execute("SELECT value FROM run WHERE key='settings'").fetchone()[0])
        if metadata["source"]!=file_hash(source) or metadata["revision"]!=REVISION:
            raise ValueError("teacher generation source mismatch")
        for row in rows:
            if counts[row["task"]]==quotas[row["task"]]:
                continue
            data=db.execute("SELECT record FROM responses WHERE id=?",(row["id"],)).fetchone()
            if data is None:
                raise ValueError("missing generation")
            item=json.loads(data[0])
            if any(item.get(key) != value for key, value in row.items()):
                raise ValueError(f"cached response differs from its candidate: {row['id']}")
            if item["review"]=="needs_human":
                verdict=humans.get(item["review_key"])
                if verdict is None:
                    raise ValueError("missing human review for "+str(item["id"]))
                item.update(review=verdict["decision"], reviewer=verdict["reviewer"])
            if item["review"]=="accepted":
                counts[item["task"]]+=1
                result.append(item)
    return result


def write_rows(path, rows):
    """Publish a complete JSONL without replacing existing review or training data."""
    import os
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",encoding="utf8",dir=path.parent,delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            for row in rows:
                tmp.write(json.dumps(row,ensure_ascii=False)+"\n")
            tmp.flush()
            os.link(temp,path)
        finally:
            temp.unlink()


def finalize(root,source,cache,reviews,output):
    quotas=QUOTAS["paired"]
    result=reviewed(root,source,cache,reviews,quotas)
    counts=Counter(row["task"] for row in result)
    if counts!=quotas:
        raise ValueError(f"insufficient reviewed candidates: {counts} / {quotas}")
    write_rows(output,result)


def export_review(cache,output):
    with closing(sqlite3.connect(f"{cache.resolve().as_uri()}?mode=ro",uri=True)) as db:
        rows=(json.loads(value) for (value,) in db.execute("SELECT record FROM responses ORDER BY rowid"))
        write_rows(output,(dict(row,decision="",reviewer="") for row in rows if row["review"]=="needs_human"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("generate","finalize","export-review"))
    for key in ("root","source","cache"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--reviews",type=Path)
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    if args.action=="generate":
        generate(args.root,args.source,args.cache)
    elif args.action=="finalize":
        if not args.output: cli.error("provide --output")
        finalize(args.root,args.source,args.cache,args.reviews,args.output)
    else:
        if not args.output: cli.error("provide --output")
        export_review(args.cache,args.output)
