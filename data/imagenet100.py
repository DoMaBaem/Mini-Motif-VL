"""Prepare deterministic ImageNet-100 manifests and load Vision train/VAL data."""
import argparse
import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

DATASET_ID = "clane9/imagenet-100"
SEED = 42
NUM_CLASSES = 100
QUOTAS = {"train": 300, "val": 50, "test": 50}


def image_hash(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    return hashlib.sha256(f"RGB:{rgb.width}:{rgb.height}:".encode() + rgb.tobytes()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def verify_splits(splits: dict[str, list[dict]]) -> None:
    seen: dict[str, str] = {}
    source_ids: set[str] = set()
    for split, rows in splits.items():
        if Counter(row["label"] for row in rows) != {label: QUOTAS[split] for label in range(NUM_CLASSES)}:
            raise ValueError(f"incorrect class counts in {split}")
        for row in rows:
            group = row["decoded_sha256"]
            if row["source_id"] in source_ids:
                raise ValueError(f'duplicate source ID: {row["source_id"]}')
            source_ids.add(row["source_id"])
            if group in seen and (seen[group] != split or split != "test"):
                raise ValueError(f"duplicate image group in {seen[group]}/{split}: {group}")
            seen[group] = split


def write_example(root: Path, split: str, source: str, index: int,
                  label: int, digest: str, image_bytes: bytes) -> dict:
    relative = f"images/{split}/{index:06d}.img"
    (root / relative).write_bytes(image_bytes)
    return {"source_id": f"{source}:{index}", "label": label,
            "decoded_sha256": digest, "path": relative}


def prepare(output: Path, requested_revision: str) -> None:
    from datasets import Image as HFImage
    from datasets import load_dataset
    from huggingface_hub import HfApi

    if output.exists():
        raise FileExistsError(f"{output} exists. Use it or specify a new output directory.")
    revision = HfApi().dataset_info(DATASET_ID, revision=requested_revision).sha
    if revision is None or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise RuntimeError("Hugging Face did not resolve the dataset to an immutable revision")
    dataset = load_dataset(DATASET_ID, revision=revision)
    train, test = (dataset[split].cast_column("image", HFImage(decode=False))
                   for split in ("train", "validation"))
    if len(test) != 5_000 or set(train["label"]) != set(range(NUM_CLASSES)):
        raise ValueError("unexpected official dataset splits or class indices")

    image_partitions: dict[str, list[dict]] = {name: [] for name in QUOTAS}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as staging:
        root = Path(staging) / "ready"
        for name in QUOTAS:
            (root / "images" / name).mkdir(parents=True)
        seen_groups = set()
        train_counts: Counter[int] = Counter()
        test_duplicates = skipped_train_duplicates = 0
        for index, row in enumerate(test):
            content = row["image"]["bytes"]
            with Image.open(io.BytesIO(content)) as img:
                digest = image_hash(img)
            test_duplicates += digest in seen_groups
            seen_groups.add(digest)
            image_partitions["test"].append(write_example(root, "test", "validation", index, row["label"],
                                                          digest, content))

        # Local RNG for the split. Sample within class by a stable shuffled source row order.
        indices = list(range(len(train)))
        random.Random(SEED).shuffle(indices)
        desired = QUOTAS["train"] + QUOTAS["val"]
        for index in indices:
            row = train[index]
            label = row["label"]
            if train_counts[label] >= desired:
                continue
            content = row["image"]["bytes"]
            with Image.open(io.BytesIO(content)) as img:
                digest = image_hash(img)
            if digest in seen_groups:
                skipped_train_duplicates += 1
                continue
            seen_groups.add(digest)
            split = "train" if train_counts[label] < QUOTAS["train"] else "val"
            image_partitions[split].append(write_example(root, split, "train", index, label, digest, content))
            train_counts[label] += 1
            if len(image_partitions["train"]) + len(image_partitions["val"]) == desired * NUM_CLASSES:
                break
        verify_splits(image_partitions)
        metadata = {
            "dataset": DATASET_ID,
            "revision": revision,
            "seed": SEED,
            "labels": train.features["label"].names,
            "counts": {},
            "sha256": {},
            "official_train_rows": len(train),
            "official_validation_rows": len(test),
            "duplicate_test_rows_retained": test_duplicates,
            "overlaps_skipped_while_selecting_train_val": skipped_train_duplicates,
        }
        for split, rows in image_partitions.items():
            payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
            (root / f"{split}.jsonl").write_bytes(payload)
            metadata["sha256"][split] = hashlib.sha256(payload).hexdigest()
            metadata["counts"][split] = len(rows)
        (root / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        root.rename(output)
    print(json.dumps(metadata, indent=2))


class VisionSplit:
    """Training only loads train/VAL manifests. Test remains available for final evaluation."""
    allowed_splits = ("train", "val")

    def __init__(self, root: Path, split: str, image_size: int, seed: int = SEED):
        if split not in self.allowed_splits:
            raise ValueError(f"allowed image splits: {self.allowed_splits}")
        from torchvision import transforms

        self.root = root
        self.split = split
        self.seed = seed
        self.epoch = 0
        self.provenance = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
        if self.provenance["seed"] != SEED or self.provenance["dataset"] != DATASET_ID:
            raise ValueError("unexpected dataset or seed")
        manifest = root / f"{split}.jsonl"
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != self.provenance["sha256"][split]:
            raise ValueError(f"manifest checksum mismatch: {split}")
        self.rows = read_rows(manifest)
        if len(self.rows) != self.provenance["counts"][split]:
            raise ValueError(f"manifest row count mismatch: {split}")
        verify_splits({split: self.rows})
        spatial = ([
            transforms.RandomResizedCrop(image_size, antialias=True),
            transforms.RandomHorizontalFlip(),
        ] if split == "train" else [
            transforms.Resize(image_size, antialias=True),
            transforms.CenterCrop(image_size),
        ])
        self.transform = transforms.Compose([*spatial, transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]
        with Image.open(self.root / row["path"]) as img:
            image = img.convert("RGB")
        if self.split == "train":
            # An item has the same augmentation after resume or a DataLoader worker change.
            seed = hashlib.sha256(f"{self.seed}:augment:{self.epoch}:{index}".encode()).digest()
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int.from_bytes(seed[:8], "big"))
                image = self.transform(image)
        else:
            image = self.transform(image)
        return image, row["label"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data-cache/imagenet100"))
    parser.add_argument("--revision", default="main", help="Resolved and recorded as an immutable revision")
    args = parser.parse_args()
    prepare(args.output.resolve(), args.revision)


if __name__ == "__main__":
    main()
