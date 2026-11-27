"""Fetch and audit the published Motif-3 reference tokenizer independently of student training."""
import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from data.language import file_hash

REPO = "Motif-Technologies/Motif-3"
REVISION = "2ed2ed5cfabffa10fdabb2fc0d0288f8e6de893a"
SHA256 = "956d8a693e0ede5283c803aba3fe1d4b46b202d9faac007f947c6f5b61ce7864"


def inspect():
    path = Path(hf_hub_download(REPO,"tokenizer.json",revision=REVISION))
    if file_hash(path) != SHA256:
        raise ValueError("published reference tokenizer digest mismatch")
    model_config = json.loads(Path(hf_hub_download(REPO,"config.json",revision=REVISION)).read_text())
    token = Tokenizer.from_file(str(path))
    probes = ["한글  수량 2개\n", "An English line.\n"]
    report = dict(repository=REPO, revision=REVISION, tokenizer_sha256=SHA256,
                  config_vocab=model_config["vocab_size"], actual_vocab=token.get_vocab_size(),
                  vocab_without_added=token.get_vocab_size(with_added_tokens=False),
                  roundtrip_checks=[token.decode(token.encode(p,add_special_tokens=False).ids,
                                                skip_special_tokens=False) == p for p in probes])
    return path, report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    path,report=inspect()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(path, json.dumps(report, indent=2), sep="\n", flush=True)
