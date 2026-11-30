import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts.prepare_submission import STAGES, VQA, git, model_card, sha256, source_archive, verify_archive


class Submission(unittest.TestCase):
    def test_exact_git_archive_includes_symlink_and_executable_and_refuses_corruption(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            git(root,"init","--template=","-q")
            (root/"a.txt").write_text("committed")
            (root/"run.sh").write_text("#!/bin/sh\n")
            (root/"run.sh").chmod(0o755)
            (root/"link").symlink_to("a.txt")
            git(root,"add",".")
            git(root,"-c","maintenance.auto=false","-c","user.email=f@fixture.invalid","-c","user.name=Fixture","commit","-qm","data")
            (root/"a.txt").write_text("uncommitted")
            output=root/"submission"
            info=source_archive(root,output,"HEAD")
            path=Path(info["path"])
            self.assertEqual(info["files"],3)
            self.assertEqual(source_archive(root,output,"HEAD"),info)
            with ZipFile(path) as z:
                self.assertEqual(z.read("Mini-Motif-VL/a.txt"),b"committed")
                self.assertEqual(z.read("Mini-Motif-VL/link"),b"a.txt")
            with ZipFile(path,"a") as z:
                z.comment=b"wrong commit"
            with self.assertRaisesRegex(ValueError,"comment"):
                source_archive(root,output,"HEAD")
            with ZipFile(path,"a") as z:
                z.comment=info['revision'].encode()
                z.writestr("extra",b"injected")
            with self.assertRaisesRegex(ValueError,"paths"):
                verify_archive(root,path,info["revision"])

    def test_model_card_binds_finished_stages_to_selected_checkpoint_and_benchmarks(self):
        def store(p, v):
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text(json.dumps(v))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            vlm=root/"results/vlm-20261128"
            final=root/"results/final-evaluation"
            tokenizer=Path("tokenizer.json")
            (root/tokenizer).write_text("fixture")
            tok=sha256(root/tokenizer)
            hashes={}
            for i,stage in enumerate(STAGES):
                run=Path("runs")/stage
                cp=run/"end.pt"
                (root/run).mkdir(parents=True)
                (root/cp).write_text(stage)
                digest=hashes[stage]=sha256(root/cp)
                term=dict(steps=100,target_tokens=1000,checkpoint="end.pt")
                store(root/run/"summary.json",term)
                s=dict(stage=stage, variant="c4", tokenizer=tok, checkpoint_sha256=digest,
                       run=str(run), steps=100,target_tokens=1000,checkpoint=str(cp),
                       final_val_ce=4-i*.5, code="fixture",train_manifest="train",val_manifest="validation",parent={"parent":hashes.get("sft","ancestor")},exposures=2000,
                       exposures_sha256="sequence",lr_schedule_sha256="lr",trainable_parameters=4 if stage=="lora" else 100)
                if stage=="lora":
                    s["lora"]={"rank":8,"alpha":16,"dropout":0.0,"targets":["q_down"]}
                store(vlm/f"{stage}-c4.json",s)
                store(final/f"{stage}-internal.json",dict(checkpoint_sha256=digest,samples=1000,data_sha256="test",
                                                         tokenizer_sha256=tok,metrics={"ce":3.}))
                store(final/f"visual-{stage}/summary.json",dict(provenance={"model":{"sha256":digest},
                      "benchmark":{"ids_sha256":"bench"}},evidence={"row_count":6329},
                      metrics={t:dict(metric=m,row_count=n,score=.1) for t,(m,n) in VQA.items()}))
            demo=dict(stage="lora",checkpoint="runs/lora/end.pt",sha256=hashes["lora"],val_ce=2.5,
                      metric="common 1000-example VAL CE")
            store(vlm/"demo-selection.json",demo)
            store(vlm/"alignment-selection.json",{"variant":"c4"})
            store(final/"selection.json",dict(demo=demo, tokenizer=tok,vlm=hashes,lm='lm',internal_vlm_test="test",
                                              benchmark_ids='bench'))
            store(final/"language/summary.json",dict(evidence={"row_count":6361},provenance={"model":"lm","tokenizer":tok,
                        "ids":{"question_ids_sha256":"bench"}},metrics={"KMMLU":{"macro_accuracy":.2}}))
            bundle=root/"checkpoint-volume/submission/student-demo"
            args=(root,root/"results",root/"out",dict(revision="f"*40,path="source.zip",sha256="zip"),tokenizer,bundle)
            with self.assertRaises(FileNotFoundError):
                model_card(*args)
            store(final/"demo.json",dict(selection=demo,examples={k:{} for k in
                  ("ko_caption","en_caption","ko_vqa","en_vqa","textvqa","docvqa")}))
            with self.assertRaises(FileNotFoundError):
                model_card(*args)
            report=root/"results/final-report/provenance.json"
            report.parent.mkdir(parents=True,exist_ok=True)
            costs=report.parent/"post-training.csv"
            costs.write_text("stage,checkpoint_sha256,trainable_parameters,trainable_pct,training_wall_hours,peak_allocated_gib,targets_per_update_second\n"+
                             f"extra_sft,{hashes['extra_sft']},100,100,2.1,4.1,100.1\nlora,{hashes['lora']},4,3.85,1.8,2.2,120.5\n")
            store(report, {"selection":json.loads((final/"selection.json").read_text()),"outputs":{"post-training.csv":sha256(costs)}})
            source=dict(stage="lora", variant="c4", checkpoint_sha256=hashes["lora"], tokenizer_sha256=tok)
            fmt="mini-motif-student-v1"
            config=dict(format=fmt, output_projection="language.embedding.weight", post_multiplier=2.0, **source)
            store(bundle/"config.json",config)
            shutil.copyfile(root/tokenizer,bundle/"tokenizer.json")
            metadata=dict(format=fmt,config_sha256=sha256(bundle/"config.json"), checkpoint_sha256=hashes["lora"],tokenizer_sha256=tok)

            def weights(meta):
                header=json.dumps({"fixture":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},
                                   "__metadata__":meta}).encode()
                header += b" "*(-len(header)%8)
                (bundle/"model.safetensors").write_bytes(len(header).to_bytes(8,"little")+header+b"\0"*4)

            def manifest():
                return dict(format=fmt, source=dict(**source,training_commit="fixture",val_ce=2.5,
                                                    selection_metric=demo["metric"], steps=100,target_tokens=1000,
                                                    train_manifest_sha256="train",val_manifest_sha256="validation",
                                                    parents={"parent":hashes["sft"]},benchmark_ids_sha256="bench",
                                                    common_language_sha256="lm", report_sha256=sha256(report)),
                            files={f:sha256(bundle/f) for f in ("model.safetensors","config.json","tokenizer.json")})

            weights(metadata)
            store(bundle/"manifest.json",manifest())
            card=model_card(*args)
            self.assertTrue(card.read_text().startswith("---\nlanguage:"))
            self.assertIn(hashes["lora"],card.read_text())
            self.assertIn("python -m demo.generate --bundle student-demo --image example.jpg",card.read_text())
            self.assertEqual((bundle/"README.md").read_bytes(),card.read_bytes())
            for digest in manifest()["files"].values():
                self.assertIn(digest,card.read_text())
            self.assertIn(sha256(bundle/"manifest.json"),card.read_text())
            self.assertEqual(model_card(*args),card)
            (bundle/"README.md").unlink()
            self.assertEqual(model_card(*args),card)
            (bundle/"README.md").write_text("retained user documentation")
            with self.assertRaisesRegex(ValueError,"existing model card"):
                model_card(*args)
            self.assertEqual((bundle/"README.md").read_text(),"retained user documentation")
            (bundle/"README.md").unlink()
            wrong=manifest()
            wrong["source"]["checkpoint_sha256"]=hashes["joint"]
            store(bundle/"manifest.json",wrong)
            with self.assertRaisesRegex(ValueError,"bundle provenance"):
                model_card(*args)
            store(bundle/"manifest.json",manifest())
            weights(dict(metadata,checkpoint_sha256=hashes["sft"]))
            with self.assertRaisesRegex(ValueError,"bundle checksum"):
                model_card(*args)
            store(bundle/"manifest.json",manifest())
            with self.assertRaisesRegex(ValueError,"safetensors metadata"):
                model_card(*args)
            weights(metadata)
            (bundle/"tokenizer.json").write_text("different tokenizer")
            store(bundle/"manifest.json",manifest())
            with self.assertRaisesRegex(ValueError,"portable tokenizer"):
                model_card(*args)
            shutil.copyfile(root/tokenizer,bundle/"tokenizer.json")
            store(bundle/"manifest.json",manifest())
            self.assertEqual(model_card(*args),card)
            (root/demo["checkpoint"]).write_text("changed weights")
            with self.assertRaisesRegex(ValueError,"checkpoint"):
                model_card(*args)
