"""Exercise VLM optimizer recovery and paired budgets without touching a GPU."""
import hashlib
import json
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from analysis.language_curves import events
from data.language import file_hash
from data.multimodal import Samples
from scripts import run_vlm_series as series
from training import multimodal as trainer
from training.config import VisionConfig


class CPUTraining:
    """Separate CPU and simulated CUDA RNG streams, both exercised by the tiny model."""
    def __init__(self):
        self.generator = torch.Generator()
        self.cuda = SimpleNamespace(
            get_rng_state=self.generator.get_state, set_rng_state=self.generator.set_state,
            max_memory_allocated=lambda:0, max_memory_reserved=lambda:0, synchronize=lambda:None,
        )

    def manual_seed(self, seed):
        torch.manual_seed(seed)
        self.generator.manual_seed(seed + 1)

    def device(self, name):
        assert name == "cuda"
        return torch.device("cpu")

    def autocast(self, *args, **kwargs):
        return nullcontext()

    def __getattr__(self, name):
        return getattr(torch, name)


class ToyStudent(torch.nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.generator = generator
        self.vision = SimpleNamespace(config=VisionConfig(), post_multiplier=2.)
        self.language = torch.nn.Module()
        self.language.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        for _ in range(11):
            block = torch.nn.Module()
            block.ffn = torch.nn.Module()
            block.ffn.register_buffer("expert_bias", torch.zeros(8))
            self.language.blocks.append(block)
        self.embedding = torch.nn.Embedding(8, 4)
        self.head = torch.nn.Linear(4, 8)

    def set_stage(self, stage):
        self.train()

    def forward(self, image, before, after, routing_stats=False):
        hidden = self.embedding(torch.cat((before, after), dim=1))
        if self.training:
            hidden = hidden + torch.rand(hidden.shape) + torch.rand(hidden.shape, generator=self.generator)
        logits = self.head(hidden)
        counts = torch.zeros((11, 8), dtype=torch.long)
        counts[:, :2] = hidden.size(1)
        return logits, hidden.square().mean().expand(11), counts, torch.ones(11)


class ToySamples(Samples):
    """Use production question ordering, paired cap, and train loop with small tensors."""
    def __init__(self, root, stage, split, seen):
        self.seen = seen
        self.split = split
        self.paired = split == "train"
        path = root/("paired.jsonl" if self.paired else "val.jsonl")
        self.digest = file_hash(path)
        self.rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.ids = {r["id"] for r in self.rows}
        self.groups = set(self.ids)
        length = 3 if stage == "kd" and self.paired else 2
        self.lengths = [length] * len(self.rows)
        self.other_lengths = [5-length] * len(self.rows)

    def batch(self, index, device):
        if self.paired:
            self.seen.append(self.rows[index]["id"])
        response = [(index+i) % 8 for i in range(self.lengths[index])]
        before = torch.tensor([[1]])
        after = torch.tensor([[2, *response]])
        return torch.zeros(1), before, after, torch.tensor([[-100, -100, *response]])


class VLMResumeTest(unittest.TestCase):
    def test_interrupted_cp5_matches_uninterrupted_optimizer_and_question_exposures(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            parent = root/"cp-4.pt"
            parent.write_bytes(b"frozen parent fixture")
            tokenizer = root/"tokenizer.json"
            Tokenizer(WordLevel({"A":0})).save(str(tokenizer))
            for name, count in (("paired",65), ("val",2)):
                rows = [dict(id=f"{name}-{i}", task="toy") for i in range(count)]
                (root/(name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
            cpu = CPUTraining()
            seen = []
            source = ToySamples(root, "kd", "train", seen)
            ref_ids = [source.rows[i]["id"] for i in source.question_order()]
            paired_hash = file_hash(root/"paired.jsonl")
            shared_sources = {"training/multimodal.py":"unchanged source digest"}
            code = {"commit":"first", "source_sha256":shared_sources}
            stack.enter_context(patch.multiple(trainer, torch=cpu, runtime=lambda:{"device":"CPU fixture"},
                assemble=lambda args,digest:(ToyStudent(cpu.generator), "b0", {"parent":file_hash(args.parent)}),
                Samples=lambda data,stage,split,tok:ToySamples(data,stage,split,seen),
                code_provenance=lambda:dict(code),
                require_verified_data=lambda data:{"tokenizer_sha256":file_hash(tokenizer)}))
            stack.enter_context(patch("data.teacher.verify_paired", return_value={"sha256":paired_hash}))

            launches = []
            def launch(_label, command):
                opts = dict(zip(command[1::2],command[2::2]))
                resume = opts.get("--resume")
                launches.append(resume)
                trainer.train(SimpleNamespace(data=root, stage=opts["--stage"], parent=parent, tokenizer=tokenizer,
                    runs=Path(opts["--runs"]), steps=None, routing=trainer.ROUTING_CONFIG, resume=resume))
            stack.enter_context(patch.object(series, "logged", launch))

            def stage(path, name):
                args = SimpleNamespace(data=root, runs=root/path/"runs", results=root/path/"results", tokenizer=tokenizer)
                args.results.mkdir(parents=True, exist_ok=True)
                return series.stage_run(args, name, "b0", "--parent", parent)

            gold = stage("gold", "extra_sft")
            self.assertEqual(seen, ref_ids)
            seen.clear()
            expected = stage("full", "kd")
            self.assertEqual(seen, ref_ids[:44])
            self.assertEqual(gold["target_tokens"], expected["target_tokens"])
            self.assertEqual(expected["target_tokens"], 130)
            self.assertEqual(expected["paired_question_order_sha256"], hashlib.sha256(
                json.dumps(ref_ids, ensure_ascii=False).encode()).hexdigest())
            self.assertEqual(gold["paired_question_order_sha256"], expected["paired_question_order_sha256"])
            self.assertEqual(gold["train_manifest"], paired_hash)
            seen.clear()
            launches.clear()

            stops = ["step-000002.pt", "cp-5-kd.pt"]
            save = trainer.checkpoint
            def interrupt_after_rename(path, data):
                save(path, data)
                if stops and path.name == stops[0]:
                    stops.pop(0)
                    with (path.parent/"metrics.jsonl").open("a") as f:
                        f.write('{"event":"checkp')
                    raise InterruptedError("power loss during checkpoint log stamp")
            stack.enter_context(patch.object(trainer, "checkpoint", interrupt_after_rename))
            with self.assertRaises(InterruptedError):
                stage("recovery", "kd")
            stage_root = root/"recovery/runs/kd-b0"
            intermediate = series.last_checkpoint(stage_root, "kd")
            self.assertEqual(intermediate.name, "step-000002.pt")
            code["commit"] = "results-only commit"
            with self.assertRaises(InterruptedError):
                stage("recovery", "kd")
            final = series.last_checkpoint(stage_root, "kd")
            self.assertEqual(final.name, "cp-5-kd.pt")
            final_hash = file_hash(final)
            resumed_setup = json.loads((final.parent/"run.json").read_text())
            self.assertEqual(resumed_setup["resume_sha256"], file_hash(intermediate))
            self.assertEqual(Path(resumed_setup["resume_from"]), intermediate)
            recovered = stage("recovery", "kd")
            self.assertEqual(launches, [None, intermediate, final])
            self.assertEqual(seen, ref_ids[:44])
            self.assertEqual((final.parent/"metrics-terminal-fragment.bin").read_bytes(), b'{"event":"checkp')
            self.assertEqual(file_hash(final), final_hash)
            self.assertEqual(recovered["checkpoint_sha256"], final_hash)
            self.assertEqual(stage("recovery","kd"), recovered)
            self.assertEqual(len(launches), 3)
            for key in ("target_tokens", "scheduler", "lr_schedule_sha256", "exposures_sha256", "steps",
                        "exposures", "final_val_ce", "by_task", "paired_question_order_sha256", "parent"):
                self.assertEqual(recovered[key], expected[key], key)
            one, two = [trainer.load(Path(info["checkpoint"])) for info in (expected,recovered)]
            self.assertTrue(one["optimizer"]["state"])
            self.assertTrue(one["model"]["language.blocks.1.ffn.expert_bias"].abs().any())
            for key in ("model","optimizer","rng","cuda_rng"):
                torch.testing.assert_close(one[key], two[key], rtol=0, atol=0, msg=key)
            for key in ("texts","targets","step"):
                self.assertEqual(one[key], two[key])
            fields = ("step","lr","ce","target_tokens","text_tokens","question_exposures","auxiliary_loss")
            def history(result):
                return [tuple(row[f] for f in fields) for row in events(Path(result["run"])) if row["event"]=="train"]
            self.assertEqual(history(expected), history(recovered))
            self.assertEqual([row[3] for row in history(recovered)], [48,96,130])
            with final.open("ab") as f:
                f.write(b"damaged")
            with self.assertRaisesRegex(ValueError, "digest"):
                stage("recovery", "kd")
            self.assertEqual(len(launches), 3)

    def test_cp5_never_dispatches_against_replaced_cp4(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root/"cp-4.pt"
            parent.write_bytes(b"original")
            (root/"alignment-selection.json").write_text(json.dumps({"variant":"b0"}))
            (root/"sft-b0.json").write_text(json.dumps({"checkpoint":str(parent), "checkpoint_sha256":file_hash(parent)}))
            parent.write_bytes(b"replacement")
            args = SimpleNamespace(data=root, results=root, phase="cp5")
            with patch.object(series, "require_verified_data"), patch("data.teacher.verify_paired"), \
                    patch.object(series, "stage_run") as dispatch:
                with self.assertRaises(ValueError):
                    series.run(args)
                dispatch.assert_not_called()
