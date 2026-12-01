"""Cross-module checks on synthetic exam pages; no private release or GPU required."""
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from PIL import Image
from torch import nn

from data.csat import ContextOverflow, ExamDataset
from evaluation.csat import evaluate_model, score
from training import exam_sft


class FixtureTokenizer:
    special = {"<BOS>": 1, "<IMAGE>": 2, "<USER>": 3, "<ASSISTANT>": 4, "<EOS>": 5}

    def token_to_id(self, text):
        return self.special.get(text)

    def encode(self, text):
        return SimpleNamespace(ids=[6 if char == "1" else 7 for char in text])

    def decode(self, ids, skip_special_tokens=False):
        return "".join("1" if token == 6 else "2" for token in ids)


def synthetic_dataset(root, split, samples):
    root.mkdir()
    (root / "dataset").mkdir()
    names, hashes = [], []
    for color, size in (("red", (7, 3)), ("blue", (3, 5))):
        stream = io.BytesIO()
        Image.new("RGB", size, color).save(stream, "PNG")
        blob = stream.getvalue()
        digest = hashlib.sha256(blob).hexdigest()
        name = f"images/{digest[:2]}/{digest}.png"
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(blob)
        names.append(name)
        hashes.append(digest)
    rows = []
    for index, (subject, answer) in enumerate(samples):
        rows.append(dict(id=f"{split}-{index}", split=split, subject=subject,
                         answer_type="integer" if subject == "math" else "mcq",
                         points=3 if subject == "math" else 2, accepted_answers=[answer],
                         answer=answer, prompt="문제", images=names, sha256=hashes,
                         image_sizes=[[7, 3], [3, 5]], passage_group_id=f"{split}-p{index}"))
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (root / "dataset" / f"{split}.jsonl").write_bytes(payload)
    config = {"dataset": {"split_sha256": {split: hashlib.sha256(payload).hexdigest()},
                          "split_sizes": {split: len(rows)}},
              "model": {"max_sequence_length": 512, "visual_tokens": 49}}
    config_file = root / "fixture.yaml"
    config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
    manifest = root / "membership.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "id"])
        writer.writerows((split, row["id"]) for row in rows)
    with patch("data.csat.CONFIG", config_file), patch("data.csat.MEMBERSHIP", manifest):
        return ExamDataset(root, split, FixtureTokenizer())


class TinyVision(nn.Module):
    def forward(self, image):
        return image.mean(dim=(1, 2, 3)).view(-1, 1, 1).expand(-1, 49, 4)


class TinyLanguage(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(context=512)
        self.embedding = nn.Embedding(8, 4)
        self.output = nn.Linear(4, 8)
        self.lora_a = nn.Parameter(torch.rand(4, 2))
        self.lora_b = nn.Parameter(torch.zeros(2, 8))

    def forward(self, embedded):
        hidden = embedded.cumsum(dim=1) / (1 + torch.arange(embedded.shape[1], device=embedded.device)[:, None])
        return (self.output(hidden) + hidden @ self.lora_a @ self.lora_b,)


class TinyStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = TinyVision()
        self.connector = nn.Identity()
        self.language = TinyLanguage()

    def set_stage(self, stage):
        if stage != "lora":
            raise ValueError(stage)
        self.train()
        self.vision.eval()
        self.connector.eval()
        for name, param in self.named_parameters():
            param.requires_grad_(name.endswith((".lora_a", ".lora_b")))

    def forward(self, image, before, after, routing_stats=False):
        language = self.language
        hidden = torch.cat((language.embedding(before), self.connector(self.vision(image)),
                            language.embedding(after)), dim=1)
        logits = language(hidden)[0]
        if routing_stats:
            counts = torch.ones(11, 8, dtype=torch.long, device=logits.device)
            return logits, logits.new_zeros(11), counts, logits.new_ones(11)
        return (logits,)


class ExamTests(unittest.TestCase):
    def test_official_points_and_failure_denominators(self):
        samples = [("kor", "mcq", "3", 2), ("kor", "mcq", "1", 3),
                   ("math", "integer", "12", 4), ("eng", "mcq", "1", 3)]
        gold = [dict(id=str(i), subject=s, answer_type=t, accepted_answers=[a], points=p)
                for i, (s, t, a, p) in enumerate(samples)]
        guesses = [{"id": "0", "prediction": "정답은 ③번."}, {"id": "2", "prediction": "012"},
                   {"id": "3", "prediction": "1", "status": "inference_error"}]
        summary, rows = score(gold, guesses)
        self.assertEqual(summary["subject_macro_accuracy_pct"], 50)
        self.assertEqual(summary["groups"]["kor"]["score_pct"], 40)
        self.assertEqual(summary["groups"]["math_integer"]["correct"], 1)
        self.assertEqual([r["status"] for r in rows], ["ok", "missing", "ok", "inference_error"])
        for value in ("① 또는 ②", "3.5", True):
            _, rows = score(gold, [dict(id="0", prediction=value)])
            self.assertEqual(rows[0]["status"], "invalid_format")
        for bad in (guesses + guesses[:1], [dict(id="unknown", prediction=1)]):
            with self.assertRaises(ValueError):
                score(gold, bad)

    def test_image_order_masks_and_blind_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = synthetic_dataset(Path(tmp) / "ds", "val", [("kor", "1")])
            self.assertEqual(ds.verify_assets(), 2)
            combined = ds.load_image(0)
            self.assertEqual(combined.size, (7, 8))
            self.assertEqual([combined.getpixel(p) for p in [(0, 0), (0, 4), (6, 4)]],
                             [(255, 0, 0), (0, 0, 255), (255, 255, 255)])
            image, before, after, labels = ds.batch(0, "cpu")
            self.assertEqual(image.shape, (1, 3, 224, 224))
            _, _, response = ds.parts(0, include_gold=True)
            self.assertEqual(after[0, -len(response):].tolist(), response)
            self.assertEqual(labels[labels != -100].tolist(), response)
            self.assertEqual(labels.shape[1], before.shape[1] + 49 + after.shape[1])
            model = TinyStudent()
            model.set_stage("lora")
            modes = [module.training for module in model.modules()]
            with patch.object(ds, "batch", wraps=ds.batch) as batch:
                summary, guesses, _ = evaluate_model(model, ds, "cpu", max_new_tokens=1)
            self.assertEqual([call.kwargs["include_gold"] for call in batch.call_args_list], [False, True])
            self.assertEqual(summary["target_tokens"], len(response))
            self.assertEqual(modes, [module.training for module in model.modules()])
            ds.rows[0].update(answer="2", accepted_answers=["2"])
            self.assertEqual(guesses, evaluate_model(model, ds, "cpu", max_new_tokens=1, compute_ce=False)[1])
            ds.rows[0]["prompt"] = "가" * 512
            with self.assertRaises(ContextOverflow):
                ds.batch(0, "cpu", include_gold=False)
            summary, _, detail = evaluate_model(model, ds, "cpu")
            self.assertEqual(summary["overall"]["n"], 1)
            self.assertEqual(detail[0]["status"], "context_overflow")
            self.assertIsNone(summary["target_ce"])
            (ds.root / ds.rows[0]["images"][0]).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                ds.load_image(0)

    def test_partial_accumulation_and_resumed_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = synthetic_dataset(root / "train", "train", [("kor", "1"), ("math", "12"), ("eng", "2")])
            val = synthetic_dataset(root / "val", "val", [("kor", "1"), ("math", "12"), ("eng", "2")])
            config = yaml.safe_load(exam_sft.DEFAULT_CONFIG.read_text(encoding="utf-8"))
            config["train"].update(gradient_accumulation_steps=2, peak_lr=0.01, min_lr=0.001)
            config["evaluation"]["max_new_tokens"] = 1
            def train_run(folder, *, resume=False):
                torch.manual_seed(43)
                model = TinyStudent()
                return exam_sft.run_training(model, train, val, torch.device("cpu"), config,
                                             root / folder, "fixture", resume=resume)

            complete = train_run("all")
            save = exam_sft._save_state
            def interrupt_after_first_update(path, state):
                save(path, state)
                if path.name == "latest.pt" and state["step"] == 1:
                    raise InterruptedError("simulated restart")

            with patch.object(exam_sft, "_save_state", side_effect=interrupt_after_first_update):
                with self.assertRaises(InterruptedError):
                    train_run("resumed")
            resumed = train_run("resumed", resume=True)
            self.assertEqual((resumed["actual_train_items"], resumed["optimizer_updates"], resumed["target_tokens"]),
                             (3, 2, 7))
            self.assertEqual(complete["selected_step"], resumed["selected_step"])
            states = [torch.load(root / name / "latest.pt", weights_only=False)
                      for name in ("all", "resumed")]
            self.assertEqual(states[0]["history"], states[1]["history"])
            self.assertEqual(states[0]["validation"], states[1]["validation"])
            for key, weight in states[0]["adapter"].items():
                torch.testing.assert_close(weight, states[1]["adapter"][key], rtol=0, atol=0)
            self.assertGreater(states[0]["adapter"]["language.lora_b"].abs().max().item(), 0)
            self.assertEqual(exam_sft.milestone_steps(74, [0, .25, .5, .75, 1]), [0, 19, 37, 56, 74])

            test = synthetic_dataset(root / "test", "test", [("eng", "1"), ("math", "12"), ("kor", "2")])
            config["dataset"]["split_sha256"]["test"] = test.digest
            args = SimpleNamespace(run=root / "resumed", data=test.root, resume=False)
            torch.manual_seed(43)
            fresh = TinyStudent()
            fresh.set_stage("lora")
            with patch.object(exam_sft, "open_split", return_value=test) as open_split:
                exam_sft.run_test(args, fresh, test.tokenizer, torch.device("cpu"), config, "fixture")
                self.assertEqual(open_split.call_args.args[1], "test")
                open_split.reset_mock()
                exam_sft.run_test(args, fresh, test.tokenizer, torch.device("cpu"), config, "fixture")
                open_split.assert_not_called()
                with self.assertRaises(ValueError):
                    exam_sft.run_test(args, fresh, test.tokenizer, torch.device("cpu"), config, "changed")
                open_split.assert_not_called()
            output = args.run / "test"
            for model_name in ("unadapted", "selected"):
                result = json.loads((output / (model_name + ".json")).read_text(encoding="utf-8"))
                self.assertEqual(result["manifest_sha256"], test.digest)
                self.assertEqual([r["id"] for r in result["predictions"]], [r["id"] for r in test.rows])
