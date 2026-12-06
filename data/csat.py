"""Prepare and read the fixed 2022–2026 academic-year CSAT and mock-exam release."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import yaml
from PIL import Image


CONFIG = Path(__file__).resolve().parents[1] / "configs/csat_lora.yaml"
MEMBERSHIP = Path(__file__).resolve().parent / "manifests/csat_2022_2026.csv"
SPLITS = ("train", "val", "test")


class ContextOverflow(ValueError):
    """An expanded image/text sequence exceeds the student's context window."""


def _stream_hash(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"File is outside the exam dataset: {name}")
    return path


def _verified_bytes(root, name, expected):
    blob = _inside(root, name).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")
    return blob


class ExamDataset:
    """One split of the frozen release. Tokenization is optional for external models."""

    def __init__(self, root, split, tokenizer=None):
        if split not in SPLITS:
            raise ValueError(f"Unknown exam split: {split}")
        self.root = Path(root).resolve()
        config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        protocol = config["dataset"]
        self.digest = protocol["split_sha256"][split]
        payload = _verified_bytes(self.root, f"dataset/{split}.jsonl", self.digest)
        self.rows = [json.loads(line) for line in payload.splitlines()]
        with MEMBERSHIP.open(encoding="utf-8", newline="") as manifest:
            expected_ids = [r["id"] for r in csv.DictReader(manifest) if r["split"] == split]
        if ([r["id"] for r in self.rows] != expected_ids
                or len(set(expected_ids)) != protocol["split_sizes"][split]
                or any(r["split"] != split for r in self.rows)):
            raise ValueError(f"Frozen split membership mismatch: {split}")

        self.assets = {}
        for row in self.rows:
            names, hashes, sizes = row["images"], row["sha256"], row["image_sizes"]
            if not names or not len(names) == len(hashes) == len(sizes):
                raise ValueError(f"Missing visual part: {row['id']}")
            for name, digest, size in zip(names, hashes, sizes):
                if (not re.fullmatch(r"[a-f0-9]{64}", digest)
                        or name not in (f"images/{digest[:2]}/{digest}.png",
                                        f"images/{digest[:2]}/{digest}.webp")):
                    raise ValueError(f"Invalid content-addressed image: {name}")
                descriptor = (digest, tuple(size))
                if self.assets.setdefault(name, descriptor) != descriptor:
                    raise ValueError(f"Inconsistent visual part: {name}")

        self.tokenizer = tokenizer
        self.special = {}
        if tokenizer is not None:
            for key in ("BOS", "IMAGE", "USER", "ASSISTANT", "EOS"):
                self.special[key] = tokenizer.token_to_id(f"<{key}>")
            if None in self.special.values() or len(set(self.special.values())) != len(self.special):
                raise ValueError("Tokenizer is missing distinct exam control tokens")
        self.visual_tokens = config["model"]["visual_tokens"]
        self.max_sequence_length = config["model"]["max_sequence_length"]

    def __len__(self):
        return len(self.rows)

    def verify_assets(self):
        for name, (digest, size) in self.assets.items():
            blob = _verified_bytes(self.root, name, digest)
            with Image.open(io.BytesIO(blob)) as image:
                if image.size != size:
                    raise ValueError(f"Image dimensions differ from the manifest: {name}")
                image.verify()
        return len(self.assets)

    def load_image(self, i):
        """Join the release's visual parts top to bottom, at source resolution."""
        pieces = []
        for name in self.rows[i]["images"]:
            digest, size = self.assets[name]
            blob = _verified_bytes(self.root, name, digest)
            with Image.open(io.BytesIO(blob)) as src:
                if src.size != size:
                    raise ValueError(f"Unexpected image dimensions: {name}")
                if src.mode == "RGBA" or "transparency" in src.info:
                    rgba = src.convert("RGBA")
                    piece = Image.new("RGB", src.size, "white")
                    piece.paste(rgba, mask=rgba.getchannel("A"))
                else:
                    piece = src.convert("RGB")
            pieces.append(piece)
        if len(pieces) == 1:
            return pieces[0]
        result = Image.new("RGB", (max(p.width for p in pieces), sum(p.height for p in pieces)), "white")
        y = 0
        for piece in pieces:
            result.paste(piece, (0, y))
            y += piece.height
        return result

    def parts(self, i, *, include_gold):
        if self.tokenizer is None:
            raise ValueError("A student tokenizer is required for token sequences")
        row = self.rows[i]
        before = [self.special["BOS"], self.special["IMAGE"]]
        prompt = [self.special["USER"], *self.tokenizer.encode(row["prompt"]).ids, self.special["ASSISTANT"]]
        response = [*self.tokenizer.encode(row.get("training_target", row["answer"])).ids, self.special["EOS"]] if include_gold else []
        if len(before) + self.visual_tokens + len(prompt) + len(response) > self.max_sequence_length:
            raise ContextOverflow(f"Expanded context exceeds {self.max_sequence_length}: {row['id']}")
        return before, prompt, response

    def valid_target_count(self, i):
        return len(self.parts(i, include_gold=True)[2])

    def batch(self, i, device, *, include_gold=True):
        import torch
        from data.multimodal import pixels
        from training.targets import multimodal_labels

        before, prompt, response = self.parts(i, include_gold=include_gold)
        image = pixels(self.load_image(i)).unsqueeze(0).to(device)

        def tensor(ids):
            return torch.tensor([ids], dtype=torch.long, device=device)

        if include_gold:
            labels = multimodal_labels(before, prompt, response)
            return image, tensor(before), tensor(prompt + response), tensor(labels)
        return image, tensor(before), tensor(prompt)


def _release_splits(root):
    splits = {s: ExamDataset(root, s) for s in SPLITS}
    seen_assets, seen_groups, seen_ids = set(), set(), set()
    for split, dataset in splits.items():
        assets = {digest for digest, _ in dataset.assets.values()}
        groups = {row["passage_group_id"] for row in dataset.rows}
        ids = {row["id"] for row in dataset.rows}
        if assets & seen_assets or groups & seen_groups or ids & seen_ids:
            raise ValueError(f"Cross-split image, passage or item overlap: {split}")
        seen_assets.update(assets)
        seen_groups.update(groups)
        seen_ids.update(ids)
    return splits


def _verify_existing(output):
    return {s: {"items": len(ds), "verified_images": ds.verify_assets()}
            for s, ds in _release_splits(output).items()}


def prepare_archive(archive, output):
    """Atomically install the three manifests and referenced images from the pinned ZIP."""
    output = Path(output).absolute()
    expected = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["dataset"]["archive_sha256"]
    with Path(archive).open("rb") as raw:
        if _stream_hash(raw) != expected:
            raise ValueError("Exam archive SHA-256 differs from the frozen release")
        if output.is_symlink():
            raise ValueError("Output may not be a symbolic link")
        if output.exists():
            return _verify_existing(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        raw.seek(0)
        with ZipFile(raw) as source, TemporaryDirectory(dir=output.parent) as temporary:
            stage = Path(temporary) / "release"
            (stage / "dataset").mkdir(parents=True)
            for split in SPLITS:
                name = f"dataset/{split}.jsonl"
                (stage / name).write_bytes(source.read(name))
            splits = _release_splits(stage)
            report = {}
            for split, dataset in splits.items():
                for name in dataset.assets:
                    path = _inside(dataset.root, name)
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_bytes(source.read(name))
                report[split] = {"items": len(dataset), "verified_images": dataset.verify_assets()}
            try:
                stage.rename(output)
            except OSError:
                if output.is_dir() and not output.is_symlink():
                    return _verify_existing(output)
                raise
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare_archive(args.archive, args.output), indent=2))
