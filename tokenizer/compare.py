"""Compare four tokenizers on the identical fixed 1,000+1,000 NFC documents."""
import argparse
import json
import time
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer

from data.language import LANGUAGES, documents, file_hash, verify_documents
from tokenizer.reference import REVISION, SHA256


def compare(root, paths):
    verify_documents(root)
    train_sha = {lang: file_hash(root / f"train-{lang}.jsonl") for lang in LANGUAGES}
    results = {}
    inputs = {lang: [row["text"] for row in documents(root / f"heldout-{lang}.jsonl")] for lang in LANGUAGES}
    for name,size,transition in [("bpe32",32768,None),("super32",32768,24576),("super64",65536,49152),("motif",None,None)]:
        path = paths[name]
        sha = file_hash(path)
        tok = Tokenizer.from_file(str(path))
        actual_size = tok.get_vocab_size()
        if name == "motif":
            if sha != SHA256:
                raise ValueError("expected the pinned Motif-3 reference tokenizer")
        else:
            recipe = json.loads((path.parent/"recipe.json").read_text())
            if (actual_size != size or recipe["transition"] != transition or recipe["sha256"] != sha
                    or recipe["train_manifest_sha256"] != train_sha):
                raise ValueError(f"{name}: incorrect tokenizer or training manifest")
        results[name] = {"sha256":sha, "actual_vocab":actual_size,
                         "vocab_without_added":tok.get_vocab_size(with_added_tokens=False),
                         "tokenizers_version":tokenizers.__version__, "languages":{}}
        if name == "motif":
            results[name]["model_revision"] = REVISION
        for lang, corpus in inputs.items():
            if len(corpus) != 1000:
                raise ValueError("expected fixed 1,000 held-out documents")
            tokens = chars = byte_count = recovered = 0
            elapsed = 0.0
            for raw in corpus:
                start = time.perf_counter()
                ids = tok.encode(raw,add_special_tokens=False).ids
                elapsed += time.perf_counter() - start
                tokens += len(ids)
                chars += len(raw)
                byte_count += len(raw.encode())
                recovered += tok.decode(ids,skip_special_tokens=False) == raw
            base = tokens if name == "bpe32" else results["bpe32"]["languages"][lang]["tokens"]
            results[name]["languages"][lang] = dict(tokens=tokens, documents=len(corpus), unicode_chars=chars,
                       utf8_bytes=byte_count, bytes_per_token=byte_count/tokens, tokens_per_character=tokens/chars,
                       saving=1-tokens/base, roundtrip=recovered/len(corpus), recovered_documents=recovered,
                       encoding_seconds=elapsed, encoding_tokens_per_second=tokens/elapsed,
                       encoding_utf8_bytes_per_second=byte_count/elapsed,
                       manifest_sha256=file_hash(root/f"heldout-{lang}.jsonl"))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("documents","bpe32","super32","super64","motif","output"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    result=compare(args.documents,vars(args))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8") as out:
        json.dump(result,out,indent=2)
        out.write("\n")
