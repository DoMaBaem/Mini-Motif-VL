"""The CP-5 branches consume identical validated source QA with no generated answer input."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers

from data import cp5_source
from data.imagenet100 import image_hash
from data.language import file_hash
from data.mm_questions import PROTOCOL
from data.multimodal import Samples


class SourceQATest(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.root=Path(stack.enter_context(TemporaryDirectory()))
        self.quota=dict(ko_vqa=1,en_vqa=1,textvqa=1,docvqa=1)
        stack.enter_context(patch.object(cp5_source,"SOURCE_QUOTAS",self.quota))
        stack.enter_context(patch.dict("data.multimodal.QUOTAS",{"cp5-source":self.quota}))
        self.tok_path=self.root/"tokenizer.json"
        names=["<BOS>","<IMAGE>","<USER>","<ASSISTANT>","<EOS>","<UNK>","word","answer","yes","no"]
        self.tok=Tokenizer(models.WordLevel({v:i for i,v in enumerate(names)},unk_token="<UNK>"))
        self.tok.pre_tokenizer=pre_tokenizers.Whitespace()
        self.tok.save(str(self.tok_path))
        (self.root/"images").mkdir()
        (self.root/"teacher-reserve").mkdir()
        (self.root/"teacher-reserve/question-identities.jsonl").write_bytes(b"")
        def source(i,task):
            im=Image.new("RGB",(3,4),(i,20,10))
            digest=image_hash(im)
            im.save(self.root/f"images/{i}.png")
            return dict(id=str(i),task=task,language="ko" if task=="ko_vqa" else "en",prompt=f"question {i}?",
                        answer="answer",revision="r",source="fixture",source_key=f"row-{i}",native_group=f"g-{i}",
                        locator={"repo":"fixture"},image=f"images/{i}.png", image_sha256=digest,image_group=f"g-{i}",
                        review_mode="freeform",teacher_answer="must never be trained")
        initial=[source(i,t) for i,t in enumerate(self.quota,1)]
        self.reserve=[source(i,t) for i,t in enumerate(self.quota,11)]
        self.reserve[0]["answer"]="word word answer"
        initial[3]["answer"]="word "*500
        self.write("teacher_candidates",initial)
        self.write("teacher-reserve/candidates",self.reserve)
        self.write("alignment",[dict(r,prompt="Describe the image.") for r in initial+self.reserve])
        self.write("joint",[dict(initial[0],prompt=initial[0]["prompt"]+"\nBe succinct.")])
        self.write("sft",[])
        self.write("val",[source(30,"docvqa")])
        self.write("test",[source(31,"docvqa")])
        self.metadata()
    def write(self,name,rows):
        (self.root/(name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    def metadata(self):
        stages=("alignment","joint","sft","val","test","teacher_candidates")
        meta=dict(protocol_version=PROTOCOL,tokenizer_sha256=file_hash(self.tok_path),source_revision=["r"],
                  screening_sha256="fixed external question audit",stages={n:{"sha256":file_hash(self.root/(n+".jsonl"))} for n in stages})
        (self.root/"dataset.json").write_text(json.dumps(meta))
        verification=dict(dataset_sha256=file_hash(self.root/"dataset.json"),
                          reserve_manifest_sha256=file_hash(self.root/"teacher-reserve/candidates.jsonl"),
                          question_identities_sha256=file_hash(self.root/"teacher-reserve/question-identities.jsonl"))
        (self.root/"input-verification.json").write_text(json.dumps(verification))

    def test_roundtrip_and_both_training_entry_points(self):
        receipt=cp5_source.prepare(self.root,self.tok_path)
        self.assertEqual(receipt,cp5_source.verify_source(self.root,self.tok_path))
        self.assertEqual(receipt,cp5_source.prepare(self.root,self.tok_path))
        self.assertEqual(receipt["counts"],self.quota)
        self.assertEqual(receipt["exposures"],4)
        self.assertEqual(receipt["steps"],1)
        self.assertEqual(receipt["target_tokens"],10)
        self.assertEqual({s["reason"] for s in receipt["excluded"]},{"joint_or_sft_question","context_overflow"})
        self.assertEqual(receipt["from_donors"][cp5_source.DONORS[1]],{"ko_vqa":1,"docvqa":1})
        branch_inputs=[]
        for stage in ("extra_sft","lora"):
            samples=Samples(self.root,stage,"train",self.tok)
            schedule=samples.schedule(None)
            self.assertFalse(samples.paired)
            self.assertEqual(samples.digest,receipt["sha256"])
            self.assertFalse(any("teacher_answer" in r or "review_mode" in r for r in samples.rows))
            self.assertEqual(sum(n for _,n in schedule),receipt["target_tokens"])
            branch_inputs.append(([r["id"] for r in samples.rows],schedule,samples.tokens))
        self.assertEqual(branch_inputs[0],branch_inputs[1])

    def test_conflicting_audit_cannot_publish_half_of_a_new_dataset(self):
        (self.root/cp5_source.AUDIT).write_text("{}")
        with self.assertRaisesRegex(ValueError,"evidence changed"):
            cp5_source.prepare(self.root,self.tok_path)
        self.assertFalse((self.root/cp5_source.MANIFEST).exists())

    def test_tampering_or_missing_stratum_is_rejected(self):
        cp5_source.prepare(self.root,self.tok_path)
        (self.root/cp5_source.MANIFEST).write_text("{}\n")
        with self.assertRaisesRegex(ValueError,"manifest or audit"):
            cp5_source.verify_source(self.root,self.tok_path)
        self.write("teacher-reserve/candidates",self.reserve[:-1])
        self.metadata()
        with self.assertRaisesRegex(ValueError,"insufficient eligible"):
            cp5_source.prepare(self.root,self.tok_path)
        self.assertEqual((self.root/cp5_source.MANIFEST).read_text(),"{}\n")
