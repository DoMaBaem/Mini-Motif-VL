"""Cache and verify the native BF16 comparison model."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from data.language import file_hash

SMOL = "HuggingFaceTB/SmolVLM-256M-Instruct"
SMOL_REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"


def cache(repo, revision):
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise ValueError("model revision differs from requested commit")
    wanted = {s.rfilename: s for s in info.siblings if "/" not in s.rfilename and
              s.rfilename.endswith((".safetensors", ".json", ".txt"))}
    if "model.safetensors" not in wanted:
        raise ValueError("missing native model weights")
    root = Path(snapshot_download(repo, revision=revision, allow_patterns=sorted(wanted)))
    verified = {}
    for name, entry in sorted(wanted.items()):
        path = root / name
        if path.stat().st_size != entry.size:
            raise ValueError(f"size mismatch for {name}")
        digest = file_hash(path)
        if entry.lfs:
            if digest != entry.lfs.sha256:
                raise ValueError(f"LFS digest mismatch for {name}")
        else:
            content = path.read_bytes()
            git_hash = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
            if git_hash != entry.blob_id:
                raise ValueError(f"Git blob mismatch for {name}")
        verified[name] = {"sha256": digest, "bytes": entry.size}
    print(f"Verified {repo} at {revision} in {root}", flush=True)
    return dict(model=repo, revision=revision, files=verified)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--include-historical-teacher",action="store_true",help="Also reproduce the earlier Teacher pilot")
    args = cli.parse_args()
    results = [cache(SMOL,SMOL_REVISION)]
    if args.include_historical_teacher:
        from data.teacher import MODEL, REVISION
        results.append(cache(MODEL,REVISION))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
