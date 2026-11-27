"""Compare the four tokenizers on the same fixed 1,000+1,000 NFC documents."""
import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer

from data.language import LANGUAGES, documents, file_hash, verify_documents


def compare(root, paths):
    verify_documents(root)
    results = {}
    for name,size in (("bpe32",32768),("super32",32768),("super64",65536),("motif",220160)):
        tok = Tokenizer.from_file(str(paths[name]))
        if tok.get_vocab_size() != size:
            raise ValueError(f"{name} vocabulary size mismatch")
        results[name] = {"sha256": file_hash(paths[name]), "languages": {}}
        for lang in LANGUAGES:
            source = root / f"heldout-{lang}.jsonl"
            tokens = chars = byte_count = recovered = 0
            for row in documents(source):
                raw = row["text"]
                ids = tok.encode(raw,add_special_tokens=False).ids
                tokens += len(ids)
                chars += len(raw)
                byte_count += len(raw.encode())
                recovered += tok.decode(ids,skip_special_tokens=False)==raw
            base = tokens if name=="bpe32" else results["bpe32"]["languages"][lang]["tokens"]
            results[name]["languages"][lang] = dict(tokens=tokens, bytes_per_token=byte_count/tokens,
                       tokens_per_character=tokens/chars,saving=1-tokens/base,roundtrip=recovered/1000,
                       manifest_sha256=file_hash(source))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("documents","bpe32","super32","super64","motif","output"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    result=compare(args.documents,vars(args))
    with args.output.open("x",encoding="utf8") as out:
        json.dump(result,out,indent=2)
