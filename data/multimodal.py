"""Consume audited image/question manifests with fixed per-stage quotas."""
import json
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as T

from data.mm_questions import PROTOCOL
from data.imagenet100 import image_hash
from data.language import file_hash
from training.targets import multimodal_labels

SOURCE_STAGES = ("extra_sft", "lora")
SOURCE_QUOTAS = {"ko_vqa": 1400, "en_vqa": 200, "textvqa": 200, "docvqa": 200}
CAP = {"ko_caption": 350, "en_caption": 150}
EVAL = {**CAP, "ko_vqa": 150, "en_vqa": 150, "textvqa": 100, "docvqa": 100}
QUOTAS = {
    "alignment": {"ko_caption": 14000, "en_caption": 6000},
    "joint": {"ko_caption": 2800, "en_caption": 1200, "ko_vqa": 2000,
             "en_vqa": 2000, "textvqa": 1000, "docvqa": 1000},
    "sft": {"ko_vqa": 7000, "en_vqa": 1000, "textvqa": 1000, "docvqa": 1000},
    "paired": SOURCE_QUOTAS.copy(),  # Archived Teacher/KD protocol.
    "cp5-source": SOURCE_QUOTAS,
}


def require_verified_data(data):
    """Verify the version and exact manifests attested by the independent input audit."""
    metadata = json.loads((data / "dataset.json").read_text())
    config_path = Path(__file__).resolve().parents[1] / "configs/multimodal/stages.json"
    if metadata.get("protocol_version") != PROTOCOL or json.loads(config_path.read_text())["data_protocol"] != PROTOCOL:
        raise ValueError("Expected the approved dataset with canonical questions and observed training images")
    verification = json.loads((data / "input-verification.json").read_text())
    if verification["dataset_sha256"] != file_hash(data / "dataset.json"):
        raise ValueError("The dataset differs from its independent verification")
    if verification["reserve_manifest_sha256"] != file_hash(data / "teacher-reserve/candidates.jsonl"):
        raise ValueError("The Teacher reserve differs from its independent verification")
    if verification["question_identities_sha256"] != file_hash(data / "teacher-reserve/question-identities.jsonl"):
        raise ValueError("The source question identities differ from the verified inputs")
    for name in ("alignment", "joint", "sft", "val", "test", "teacher_candidates"):
        if file_hash(data / f"{name}.jsonl") != metadata["stages"][name]["sha256"]:
            raise ValueError(f"Changed verified manifest: {name}")
    return metadata


def pixels(image):
    image = image.convert("RGB")
    ratio = 224 / max(image.size)
    scaled = image.resize(tuple(max(1, round(side * ratio)) for side in image.size), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (224, 224))
    canvas.paste(scaled, ((224 - scaled.width) // 2, (224 - scaled.height) // 2))
    return T.normalize(T.to_tensor(canvas), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class Samples:
    def __init__(self, root, stage, split, tokenizer):
        self.root = root
        self.split = split
        self.kd = stage == "kd" and split == "train"
        self.paired = self.kd  # Historical Teacher-backed KD reads its own archived manifest.
        name = "cp5-source" if stage in SOURCE_STAGES and split == "train" else stage
        if self.paired:
            name = "paired"
        self.path = root / (f"{name}.jsonl" if split == "train" else f"{split}.jsonl")
        self.digest = file_hash(self.path)
        self.rows = []
        self.lengths = []
        self.other_lengths = []
        self.groups = set()
        self.ids = set()
        self.keys = set()
        self.tokens = []
        get = tokenizer.token_to_id
        special = {name: get("<" + name + ">") for name in ("BOS", "IMAGE", "USER", "ASSISTANT", "EOS")}
        if None in special.values():
            raise ValueError("missing special token")
        with self.path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                if split != "train" and stage == "alignment" and row["task"] not in CAP:
                    continue
                key = (row["image_sha256"], row["prompt"])
                if row["id"] in self.ids or key in self.keys or not row["revision"]:
                    raise ValueError("missing provenance or duplicate sample")
                self.ids.add(row["id"])
                self.keys.add(key)
                self.groups.update((("image", row["image_sha256"]), ("group", row["image_group"])))
                prefix = [special["BOS"], special["IMAGE"]]
                prompt = [special["USER"], *tokenizer.encode(row["prompt"]).ids, special["ASSISTANT"]]
                source = tokenizer.encode(row["answer"]).ids + [special["EOS"]]
                if not row["answer"].strip():
                    raise ValueError("empty source response")
                response = source
                if self.paired:
                    if row["review"] != "accepted" or not row["teacher_revision"] or not row["teacher_answer"].strip():
                        raise ValueError("paired question missing accepted teacher record")
                    teacher = tokenizer.encode(row["teacher_answer"]).ids + [special["EOS"]]
                    multimodal_labels(prefix, prompt, teacher)
                    multimodal_labels(prefix, prompt, source)
                    response = teacher if self.kd else source
                    self.other_lengths.append(len(source if self.kd else teacher))
                labels = multimodal_labels(prefix, prompt, response)
                self.rows.append(row)
                self.tokens.append((prefix, prompt + response, labels))
                self.lengths.append(len(response))
        required = QUOTAS[name] if split == "train" else (CAP if stage == "alignment" else EVAL)
        if Counter(r["task"] for r in self.rows) != required:
            raise ValueError(f"unexpected {split}/{stage} stratum counts")

    def batch(self, i, device):
        row = self.rows[i]
        with Image.open(self.root / row["image"]) as image:
            if image_hash(image) != row["image_sha256"]:
                raise ValueError(f"decoded RGB hash mismatch: {row['id']}")
            image_tensor = pixels(image).unsqueeze(0).to(device)
        return (image_tensor, *(torch.tensor([values], device=device) for values in self.tokens[i]))

    def question_order(self):
        order = list(range(len(self.rows)))
        random.Random(42).shuffle(order)
        return order

    def schedule(self, steps):
        order = self.question_order()
        if self.paired:
            remaining = min(sum(self.lengths), sum(self.other_lengths))
            result = []
            for index in order:
                n = min(self.lengths[index], remaining)
                result.append((index, n))
                remaining -= n
                if not remaining:
                    break
            return result
        if steps is not None and steps != (len(order) + 15) // 16:
            raise ValueError("the approved stage budget is exactly one epoch")
        return [(i, self.lengths[i]) for i in order]
