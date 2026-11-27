"""Two-stage curriculum using PythonNut/superbpe's pinned tokenizers fork."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from data.language import LANGUAGES, documents, file_hash, verify_documents

SPECIAL = ["<BOS>", "<EOS>", "<PAD>", "<UNK>", "<IMAGE>", "<USER>", "<ASSISTANT>", "<SYSTEM>"]
REGEX_STAGE1 = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
REGEX_STAGE2 = r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)"
RECIPES = {"bpe32": (32768, None), "super32": (32768, 24576), "super64": (65536, 49152)}


def corpus(root):
    for lang, mib in zip(LANGUAGES, (140, 60)):
        remaining = mib * 1024**2
        for row in documents(root / f"train-{lang}.jsonl"):
            sample = row["text"].encode()[:remaining].decode(errors="ignore")
            if sample:
                yield sample
                remaining -= len(sample.encode())
            if not remaining:
                break
        if remaining:
            raise ValueError(f"insufficient NFC training bytes in {lang}: {remaining} missing")


def fit(root, size, regex):
    model = Tokenizer(models.BPE(unk_token="<UNK>"))
    model.normalizer = normalizers.NFC()
    model.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(regex), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    model.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=SPECIAL, show_progress=False)
    model.train_from_iterator(corpus(root), trainer=trainer)
    if model.get_vocab_size() != size:
        raise ValueError("corpus did not produce the requested vocabulary")
    return model


def train(root, output, name):
    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    verify_documents(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    size, transition = RECIPES[name]
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "model"
        work.mkdir()
        previous = Path.cwd()
        try:
            os.chdir(work)
            model = fit(root, transition or size, REGEX_STAGE1)
            if transition:
                inherited = json.loads(model.to_str())["model"]["merges"]
                model.model.save(".")
                model = fit(root, size, REGEX_STAGE2)
                final = json.loads(model.to_str())["model"]["merges"]
                if final[:len(inherited)] != inherited:
                    raise ValueError("curriculum prefix mismatch: install the pinned SuperBPE fork")
            model.save("tokenizer.json")
            Path("recipe.json").write_text(json.dumps(dict(
                transition=transition, vocab_size=size, bytes_ko=140*1024**2, bytes_en=60*1024**2,
                special=SPECIAL, sha256=file_hash(Path("tokenizer.json")),
                train_manifest_sha256={lang: file_hash(root / f"train-{lang}.jsonl") for lang in LANGUAGES}
            ), indent=2))
        finally:
            os.chdir(previous)
        os.rename(work, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--documents", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--recipe", choices=RECIPES, required=True)
    args = cli.parse_args()
    train(args.documents, args.output, args.recipe)
