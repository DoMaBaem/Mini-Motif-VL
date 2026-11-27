"""Cache immutable raw FineWeb train shards before any corpus split or tokenizer fitting."""
import argparse
import json
import random
import re
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from data.language import SOURCES, file_hash

REVISIONS = {"ko":"af9c13333eb981300149d5ca60a8e9d659b276b9",
             "en":"87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"}


def source_files(lang):
    repo, rev = SOURCES[lang], REVISIONS[lang]
    api = HfApi()
    prefix = "data/kor_Hang/train" if lang=="ko" else "data"
    pattern = r"data/kor_Hang/train/[^/]+\.parquet" if lang=="ko" else r"data/CC-MAIN-[^/]+/[^/]+\.parquet"
    files = sorted(entry.path for entry in api.list_repo_tree(repo, path_in_repo=prefix, revision=rev,
                   repo_type="dataset",recursive=(lang=="en")) if re.fullmatch(pattern,entry.path))
    if not files:
        raise ValueError(f"no {lang} shards under approved source")
    rng = random.Random(42)
    rng.shuffle(files)
    return files, rng


def stage(lang):
    import pyarrow.parquet as pq
    repo, rev = SOURCES[lang], REVISIONS[lang]
    files, _ = source_files(lang)
    name = files[0]
    print(lang, "caching raw source shard", name, flush=True)
    path = Path(hf_hub_download(repo,name,revision=rev,repo_type="dataset"))
    source = HfApi().get_paths_info(repo,paths=[name],revision=rev,repo_type="dataset")[0]
    digest = file_hash(path)
    if path.stat().st_size!=source.size or not source.lfs or digest!=source.lfs.sha256:
        raise ValueError("source shard size or LFS SHA mismatch")
    data = pq.ParquetFile(path)
    columns = ["id","url","text"]
    if not set(columns).issubset(data.schema_arrow.names):
        raise ValueError("source lacks required document fields")
    one = next(data.iter_batches(batch_size=1,columns=columns)).to_pylist()[0]
    if not all(isinstance(one[col],str) and one[col] for col in columns):
        raise ValueError("unexpected raw document schema")
    return dict(language=lang,repository=repo,revision=rev,shard=name,shard_sha256=digest,
                bytes=source.size,source_shards=len(files),rows=data.metadata.num_rows,row_groups=data.num_row_groups,
                document_columns=columns)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--language",choices=("ko","en"),required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    report=stage(args.language)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps(report,indent=2),flush=True)
