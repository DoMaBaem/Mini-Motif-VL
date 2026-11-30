import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from safetensors import safe_open
from tokenizers import Tokenizer, models, pre_tokenizers
from torch import nn

from data.language import file_hash
from demo.generate import DEMO_STAGES, Generator, verify_bundle
from scripts.package_demo import package
from training.config import VISION_VARIANTS


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3,4)

    def forward(self, image):
        return self.proj(image.mean(dim=(2,3)))[:,None,:].expand(-1,49,-1) * self.post_multiplier


class TinyLanguage(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10,4)
        self.output = nn.Linear(4,10,bias=False)
        self.output.weight = self.embedding.weight
        self.register_buffer("expert_bias",torch.arange(4,dtype=torch.float32)/8)

    def forward(self, x):
        return self.output(x + self.expert_bias + x.mean(1,keepdim=True)),None,None


class TinyStudent(nn.Module):
    def __init__(self, _config, multiplier):
        super().__init__()
        self.vision = TinyVision()
        self.vision.post_multiplier = multiplier
        self.connector = nn.Linear(4,4)
        self.language = TinyLanguage()


class PortableDemoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.results = self.root/"results"
        self.vlm = self.results/"vlm-20261128"
        self.final = self.results/"final-evaluation"
        self.report = self.results/"final-report"
        self.out = self.root/"submission"/"student-demo"
        self.tok = self.root/"training-tokenizer.json"
        names = ["<BOS>","<IMAGE>","<USER>","<ASSISTANT>","<EOS>","<UNK>","answer","red","blue","object"]
        words = {name:i for i,name in enumerate(names)}
        words.update({f"unused{i}":i for i in range(10,32768)})
        tok = Tokenizer(models.WordLevel(words,unk_token="<UNK>"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(self.tok))
        self.tok_sha = file_hash(self.tok)
        self.model = TinyStudent(None,2.0)
        with torch.no_grad():
            self.model.connector.weight.zero_()
            self.model.connector.bias.fill_(.5)
            self.model.language.embedding.weight.zero_()
            self.model.language.embedding.weight[6].fill_(5)
            self.model.language.expert_bias.copy_(torch.tensor([.125,1,3,5]))
        self.run = self.root/"run"
        self.run.mkdir()
        self.cp = self.run/"terminal.pt"
        self.saved = dict(stage="sft",variant="b0",complete=True,step=9,targets=123,
                          tokenizer=self.tok_sha,vision_config=asdict(VISION_VARIANTS["b0"]),post_multiplier=2.0,
                          info=dict(parent={"parent":"ancestor"},train="train",val="val"),model=self.model.state_dict(),
                          optimizer={"fixture_marker":"must never appear in bundle"},rng=torch.get_rng_state())
        self.evidence()
        for namespace in ("demo.generate","scripts.package_demo"):
            p = patch(namespace+".build_student",TinyStudent)
            p.start()
            self.addCleanup(p.stop)

    def write(self,path,obj):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(obj))

    def evidence(self):
        torch.save(self.saved,self.cp)
        digest = file_hash(self.cp)
        winner = self.saved["stage"]
        selection = dict(stage=winner,checkpoint=str(self.cp),sha256=digest,val_ce=2.2,metric="common 1000-example VAL CE")
        self.write(self.vlm/"demo-selection.json",selection)
        self.write(self.vlm/"alignment-selection.json",{"variant":"b0"})
        by_stage = {}
        stages = ("joint","sft","extra_sft","kd") if winner == "kd" else DEMO_STAGES
        for s in stages:
            by_stage[s] = digest if s == winner else "another-"+s
            self.write(self.vlm/f"{s}-b0.json",dict(stage=s,variant="b0",checkpoint=str(self.cp),
                       checkpoint_sha256=by_stage[s],code="train-commit",tokenizer=self.tok_sha,run=str(self.run),
                       steps=9,target_tokens=123,train_manifest="train",val_manifest="val",parent={"parent":"ancestor"},
                       final_val_ce=2.2 if s == winner else 3))
        self.write(self.run/"summary.json",dict(checkpoint=self.cp.name,checkpoint_sha256=digest,steps=9,target_tokens=123))
        final_selection = dict(demo=selection,vlm=by_stage,tokenizer=self.tok_sha,benchmark_ids="bench",lm="common-lm")
        self.write(self.final/"selection.json",final_selection)
        demo = dict(selection=selection,examples={k:{} for k in ("ko_caption","en_caption","ko_vqa","en_vqa","textvqa","docvqa")})
        self.write(self.final/"demo.json",demo)
        self.write(self.report/"demo.json",demo)
        self.write(self.report/"provenance.json",dict(selection=final_selection,outputs={"demo.json":file_hash(self.report/"demo.json")}))

    def test_exact_tensor_and_generated_response_parity_with_portable_source_removed(self):
        native = Generator(self.cp,self.tok,"cpu")
        first = package(self.results,self.tok,self.out)
        self.assertEqual({p.name for p in self.out.iterdir()},{"manifest.json","config.json","model.safetensors","tokenizer.json"})
        (self.out/"README.md").write_text("Local model card")
        self.assertEqual(package(self.results,self.tok,self.out),first)
        self.assertEqual((self.out/"tokenizer.json").read_bytes(),self.tok.read_bytes())
        with safe_open(str(self.out/"model.safetensors"),framework="pt",device="cpu") as f:
            self.assertEqual(len({k for k in f.keys() if k in ("language.embedding.weight","language.output.weight")}),1)
            self.assertFalse(any("optimizer" in k for k in f.keys()))
        relocated = self.root/"offline-copy"
        self.out.rename(relocated)
        self.cp.unlink()
        self.tok.unlink()
        portable = Generator.from_bundle(relocated,"cpu")
        for k,t in native.model.state_dict().items():
            self.assertTrue(torch.equal(t,portable.model.state_dict()[k]),k)
        self.assertIs(portable.model.language.output.weight,portable.model.language.embedding.weight)
        image = Image.new("RGB",(18,27),"red")
        with torch.inference_mode():
            a = native.answer_with_stats(image,"red object",2)
            b = portable.answer_with_stats(image,"red object",2)
        self.assertEqual(a[0],"answer answer")
        self.assertEqual(a[0],b[0])
        for k in ("input_positions","generated_positions","visual_positions","frames","max_new_tokens"):
            self.assertEqual(a[1][k],b[1][k])

    def test_incomplete_checkpoint_and_wrong_tokenizer_leave_no_export(self):
        self.saved["complete"] = False
        self.evidence()
        with self.assertRaisesRegex(ValueError,"incomplete"):
            package(self.results,self.tok,self.out)
        self.assertFalse(self.out.exists())
        self.tok.write_text("{}")
        with self.assertRaisesRegex(ValueError,"tokenizer"):
            package(self.results,self.tok,self.out)
        self.assertFalse(self.out.exists())

    def test_lora_and_archived_kd_native_selection_export(self):
        for stage in ("lora","kd"):
            with self.subTest(stage=stage):
                self.saved["stage"] = stage
                self.evidence()
                native = Generator(self.cp,self.tok,"cpu")
                out=self.out.with_name(stage)
                manifest = package(self.results,self.tok,out)
                self.assertEqual(manifest["source"]["stage"],stage)
                portable = Generator.from_bundle(out,"cpu")
                torch.testing.assert_close(native.model.state_dict(),portable.model.state_dict(),rtol=0,atol=0)

    def test_conflicting_tied_weights_and_wrong_selection_are_rejected(self):
        key = "language.output.weight"
        self.saved["model"][key] = self.saved["model"][key].clone()+1
        self.evidence()
        with self.assertRaisesRegex(ValueError,"conflicting tied"):
            package(self.results,self.tok,self.out)
        self.assertFalse(self.out.exists())
        selected = self.vlm/"demo-selection.json"
        obj = json.loads(selected.read_text())
        obj["stage"] = "kd"
        self.write(selected,obj)
        with self.assertRaisesRegex(ValueError,"mixed"):
            package(self.results,self.tok,self.out)

    def test_binds_config_to_weights_and_refuses_partial_existing_output(self):
        self.out.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            package(self.results,self.tok,self.out)
        self.out.rmdir()
        package(self.results,self.tok,self.out)
        cfg = self.out/"config.json"
        m = self.out/"manifest.json"
        config = json.loads(cfg.read_text())
        config["post_multiplier"] = 1.0
        self.write(cfg,config)
        manifest = json.loads(m.read_text())
        manifest["files"]["config.json"] = file_hash(cfg)
        self.write(m,manifest)
        with self.assertRaisesRegex(ValueError,"different checkpoint, tokenizer or config"):
            Generator.from_bundle(self.out,"cpu")
        (self.out/"tokenizer.json").unlink()
        with self.assertRaisesRegex(ValueError,"tokenizer.json"):
            verify_bundle(self.out)


if __name__ == "__main__":
    unittest.main()
