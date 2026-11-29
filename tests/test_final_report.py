import csv
import json
import sqlite3
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from analysis.final_report import (Inputs, language_rows, processor_ranges, publish, teacher_report,
                                   training_cost, validate_cp5, visual_rows)
from data.language import file_hash
from evaluation.language import summarize as language_scores
from evaluation.visual import summarize as visual_scores


class FinalReportTests(unittest.TestCase):
    def test_language_subject_macro_failures_and_native_f1_scale(self):
        tasks = ["KoBEST/hellaswag", "KMMLU/A", "KMMLU/B", "KMMLU/B"]
        preds = [-1,1,0,0]
        rows = [dict(task=t, gold=0,prediction=p,normalized_prediction=p,failure="context_overflow" if p==-1 else None)
                for t,p in zip(tasks,preds)]
        p = dict(model="cp1",tokenizer="tok",ids={"question_ids_sha256":"ids"},shots=0)
        summary = dict(provenance=p,evidence=dict(row_count=4),metrics=language_scores(rows))
        selection = dict(lm="cp1",tokenizer="tok",benchmark_ids="ids")
        result = {r["task"]:r for r in language_rows(summary,selection,Counter(tasks),
                                                     {"KoBEST/hellaswag":Counter(context_overflow=1)})}
        self.assertEqual(result["KMMLU"]["macro_accuracy_pct"],50)
        self.assertEqual(result["KMMLU"]["n"],3)
        self.assertIsNone(result["KMMLU/A"]["acc_norm_pct"])
        self.assertEqual(result["KoBEST/hellaswag"]["context_overflow_pct"],100)
        self.assertEqual(result["KoBEST/hellaswag"]["macro_f1"],0)
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            language_rows(summary,dict(selection,lm="older"),Counter(tasks),{})

    def test_visual_group_denominator_and_rotated_row_failures(self):
        def row(task,group,score,failure=None):
            return dict(task=task,group=group,score=score,failure=failure)
        rows = [row("TextVQA","t",.3),row("DocVQA","d",.82),
                row("K-MMBench","a",1),row("K-MMBench","a",0,"invalid_choice"),
                row("K-MMBench","b",1),row("K-MMBench","b",1)]
        counts = Counter(r["task"] for r in rows)
        benchmark = {"ids_sha256":"ids","questions_sha256":"content"}
        p = dict(model=dict(sha256="sft",tokenizer="tok"),benchmark=benchmark,shots=0,greedy=True,
                 max_new_tokens={"TextVQA":64,"DocVQA":64,"K-MMBench":8})
        summary = dict(provenance=p,evidence=dict(row_count=6),metrics=visual_scores(rows))
        selection = dict(vlm={"sft":"sft"},tokenizer="tok",benchmark_ids="ids")
        circular = visual_rows(summary,"sft",selection,benchmark,counts,2,20)[-1]
        self.assertEqual((circular["row_count"],circular["scoring_denominator"],circular["invalid_choice"],
                          circular["score_pct"],circular["missing_rows"]),(4,2,1,50,0))
        with self.assertRaisesRegex(ValueError,"manifest"):
            visual_rows(summary,"sft",selection,dict(benchmark,questions_sha256="different"),counts,2,20)
        with self.assertRaisesRegex(ValueError,"denominator"):
            visual_rows(summary,"sft",selection,benchmark,counts,4,20)

    def test_paired_equal_tokens_allow_different_questions_but_reject_shifted_order(self):
        a = dict(parent={"parent":"cp4"},tokenizer="tok",seed=42,train_manifest="paired",
                 val_manifest="val",scheduler={"lr":1e-5},paired_question_order_sha256="order",target_tokens=801,
                 final_val_ce=3.1,exposures=160)
        stages = dict(extra_sft=a,kd=dict(a,exposures=91,final_val_ce=2.8),sft=dict(checkpoint_sha256="cp4"))
        paired = dict(parent_sha256="cp4",target_tokens=801,train_manifest="paired",question_order="order",
                      question_exposures={"extra_sft":160,"kd":91},branches={"extra_sft":3.1,"kd":2.8})
        validate_cp5(stages,paired)
        for field,value in (("target_tokens",800),("paired_question_order_sha256","changed")):
            with self.assertRaisesRegex(ValueError,"CP-5"):
                validate_cp5(dict(stages,kd=dict(stages["kd"],**{field:value})),paired)

    def test_update_cost_does_not_drop_validation_or_count_resume_downtime(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"run.json").write_text("{}")
            (folder/"metrics.jsonl").touch()
            def update(i,t):
                return dict(event="train",step=i,seconds=1,timestamp_utc=f"2026-01-01T00:{t}+00:00",target_tokens=i*8,
                            question_exposures=i*16,peak_allocated_bytes=2**30,peak_reserved_bytes=2**30)
            history = [update(1,"00:01"),dict(event="checkpoint",timestamp_utc="2026-01-01T00:00:05+00:00"),
                       dict(event="resume"),update(2,"45:01"),dict(event="checkpoint",timestamp_utc="2026-01-01T00:45:04+00:00")]
            rec = dict(run=folder,steps=2,target_tokens=16,exposures=32)
            with patch("analysis.final_report.events",return_value=history):
                costs = training_cost(Inputs(),rec)
                self.assertAlmostEqual(costs["training_wall_hours"]*3600,9)
                self.assertAlmostEqual(costs["training_update_hours"]*3600,2)
                self.assertEqual(costs["peak_allocated_gib"],1)

    def test_teacher_review_distinguishes_overflow_from_rejected_and_counts_all_costs(self):
        def lines(path,rows):
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paired = folder/"paired.jsonl"
            lines(paired,[dict(id="a",task="ko_vqa",review_key="a")])
            lines(folder/"replacement-audit.jsonl",[dict(round=0,source_sha256="source",attempts_by_task={"ko_vqa":3},
                                                         over_context=["b"],cumulative_accepted=1,remaining_by_task={})])
            with sqlite3.connect(folder/"responses.sqlite") as db:
                db.execute("create table run(key text,value text)")
                db.execute("insert into run values ('settings',?)",(json.dumps(dict(source="source",revision="rev")),))
                db.execute("create table responses (id text,record text)")
                for key in "abc":
                    obj = dict(id=key,teacher_revision="rev",task="ko_vqa",review_key=key,seconds=2,
                               peak_allocated_bytes=2**30,teacher_prompt="Q\nShort",prompt="Q")
                    db.execute("insert into responses values (?,?)",(key,json.dumps(obj)))
            with patch("analysis.final_report.QUOTAS",{"paired":{"ko_vqa":1}}):
                stats = teacher_report(Inputs(),folder,folder,file_hash(paired))
            self.assertEqual([stats[k] for k in ("generated","review_passed","rejected","over_context","accepted")],
                             [3,2,1,1,1])
            self.assertEqual(stats["generation_hours"]*3600,6)

    def test_processor_includes_context_overflows(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"responses.sqlite"
            with sqlite3.connect(path) as db:
                db.execute("create table results(task text,value text)")
                for length,generated in ((80,3),(900,0)):
                    processor = dict(input_positions=length,visual_positions=49,native_context=512,frames=1,local_crops=0,
                                     global_frames=1,max_new_tokens=64,generated_positions=generated,processor_image_hw=[224,224])
                    db.execute("insert into results values ('DocVQA',?)",(json.dumps({"processor":processor}),))
            out = processor_ranges(Inputs(),path,{"DocVQA":2})
            self.assertEqual(out["DocVQA"]["input_positions"],[80,900])
            self.assertEqual(out["DocVQA"]["generated_positions"],[0,3])

    def test_report_plots_csv_and_manifest_publish_atomically_and_repeat(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/"final"
            tables = {
                "vision-test":[dict(role="B0",variant="b0",test_top1_pct=31)],
                "language-benchmarks":[dict(task="KoBEST/wic",accuracy_pct=41,macro_f1=.35,macro_accuracy_pct=None),
                                       dict(task="KMMLU/B",accuracy_pct=20,macro_f1=None,macro_accuracy_pct=None),
                                       dict(task="KMMLU",accuracy_pct=None,macro_f1=None,macro_accuracy_pct=20)],
                "visual-benchmarks":[dict(task=t,model="CP-3 Joint",metric=m,score_pct=0)
                                      for t,m in (("TextVQA","VQA_consensus"),("DocVQA","ANLS"),("K-MMBench","CircularEval"))],
                "post-training":[dict(stage="joint",model="CP-3 Joint",val_ce=3,test_ce=3.2,training_wall_hours=.9,teacher_generation_hours=0)]
            }
            args = SimpleNamespace(output=output)
            with patch("analysis.final_report.consolidate",side_effect=lambda _: (tables,{},{"examples":{}},{})):
                publish(args)
                publish(args)
                manifest = json.loads((output/"provenance.json").read_text())
                for name,digest in manifest["outputs"].items():
                    self.assertEqual(file_hash(output/name),digest)
                with (output/"language-benchmarks.csv").open() as stream:
                    self.assertEqual(list(csv.DictReader(stream))[0]["macro_f1"],"0.35")
                with patch("analysis.final_report.save_figures",side_effect=RuntimeError("interrupted")):
                    with self.assertRaisesRegex(RuntimeError,"interrupted"):
                        publish(SimpleNamespace(output=output.parent/"incomplete"))
                self.assertFalse((output.parent/"incomplete").exists())


if __name__ == "__main__":
    unittest.main()
