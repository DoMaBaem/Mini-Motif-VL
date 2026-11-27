"""Make disjoint FineWeb document pools in Seed-42 shard and row-group order."""
import argparse
import hashlib
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from data.benchmark_questions import normalize
from data.fineweb_source import REVISIONS, source_files
from data.language import BUDGETS, LANGUAGES, SOURCES, file_hash, verify_documents

def benchmark_filter(path):
    import ahocorasick

    meta=json.loads((path/"metadata.json").read_text())
    raw=path/"questions.jsonl"
    if file_hash(raw)!=meta["sha256"]:
        raise ValueError("benchmark input manifest hash mismatch")
    index=ahocorasick.Automaton()
    with raw.open(encoding="utf8") as stream:
        for line in stream:
            index.add_word(json.loads(line),True)
    if len(index)!=meta["normalized_phrases"]:
        raise ValueError("incomplete benchmark input index")
    index.make_automaton()
    return index


def source_rows(lang):
    repo,rev=SOURCES[lang],REVISIONS[lang]
    files, rng = source_files(lang)
    for file in files:
        path = hf_hub_download(repo, file, repo_type="dataset", revision=rev)
        with pq.ParquetFile(path) as data:
            groups = list(range(data.num_row_groups))
            rng.shuffle(groups)
            for group in groups:
                rows = data.read_row_group(group, columns=["text", "id", "url"]).to_pylist()
                rng.shuffle(rows)
                for row in rows:
                    yield row, file, group


def split_for_url(group_digest, language_index):
    # Choose partitions proportional to the target quotas of this language.
    sizes = [BUDGETS[split][language_index] for split in ("val", "test", "train")]
    unit = math.gcd(*sizes)
    sizes = [size // unit for size in sizes]
    digest = hashlib.sha256(b"42:" + group_digest).digest()
    slot = int.from_bytes(digest[:8], "big") % sum(sizes)
    if slot < sizes[0]:
        return "val"
    return "test" if slot < sum(sizes[:2]) else "train"


def prepare(output, benchmarks, bytes_per_target):
    if output.exists():
        raise FileExistsError(output)
    if bytes_per_target < 1:
        raise ValueError("pool size must be positive")
    blocker=benchmark_filter(benchmarks)
    seen_text,seen_url,seen_id=set(),set(),set()
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root=Path(tmp)/"ready"
        root.mkdir()
        reports={}
        for lang_index,lang in enumerate(LANGUAGES):
            # The byte envelope sizes only the candidate pool. Packing has an exact token cap.
            sizes={s:n[lang_index]*bytes_per_target for s,n in BUDGETS.items()}
            sizes["train"]=max(sizes["train"],(140 if lang=="ko" else 60)*1024**2)
            counts,nbytes=Counter(),Counter()
            skipped=Counter()
            handles={split:(root/f"{split}-{lang}.jsonl").open("w",encoding="utf8")
                     for split in ("heldout","train","val","test")}
            try:
                for row,file,group in source_rows(lang):
                    raw=unicodedata.normalize("NFC",row["text"] or "")
                    url=row["url"]
                    identifier=row["id"]
                    if not raw.strip() or not url or not identifier:
                        skipped["missing"]+=1
                        continue
                    text_digest=hashlib.sha256(raw.encode()).digest()
                    group_digest=hashlib.sha256(url.encode()).digest()
                    id_key=(lang,identifier)
                    if text_digest in seen_text or group_digest in seen_url or id_key in seen_id:
                        skipped["duplicate"]+=1
                        continue
                    if next(blocker.iter(normalize(raw)),None) is not None:
                        skipped["benchmark_overlap"]+=1
                        continue
                    if counts["heldout"]<1000:
                        split="heldout"
                    else:
                        # Remaining disjoint groups follow the declared target budget ratio.
                        split=split_for_url(group_digest, lang_index)
                        if nbytes[split]>=sizes[split]:
                            continue
                    seen_text.add(text_digest)
                    seen_url.add(group_digest)
                    seen_id.add(id_key)
                    encoded=dict(id=identifier,group=group_digest.hex(),source=SOURCES[lang],revision=REVISIONS[lang],
                                 shard=file,row_group=group,text=raw)
                    handles[split].write(json.dumps(encoded,ensure_ascii=False)+"\n")
                    counts[split]+=1
                    nbytes[split]+=len(raw.encode())
                    if sum(counts.values())%10000==0:
                        print(lang,dict(counts),dict(nbytes),flush=True)
                    if counts["heldout"]==1000 and all(nbytes[s]>=n for s,n in sizes.items()):
                        break
                if counts["heldout"]!=1000 or any(nbytes[s]<n for s,n in sizes.items()):
                    raise ValueError(f"{lang} source exhausted")
            finally:
                for handle in handles.values():
                    handle.close()
            reports[lang]=dict(documents=dict(counts),bytes=dict(nbytes),skipped=dict(skipped))
        verify_documents(root)
        (root/"manifest.json").write_text(json.dumps(dict(seed=42,revisions=REVISIONS,
            budgets=BUDGETS, deduplication="source ID, exact URL and NFC text; global exact text and URL",
            benchmark_sha256=file_hash(benchmarks/"questions.jsonl"),reports=reports,
            candidate_pool_bytes_per_target=bytes_per_target),indent=2))
        root.rename(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--benchmarks",type=Path,required=True)
    p.add_argument("--pool-bytes-per-target",type=int,default=8)
    args=p.parse_args()
    prepare(args.output,args.benchmarks,args.pool_bytes_per_target)
