import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from data.imagenet100 import image_hash
from data.teacher import read_rows
from scripts.review_teacher import (load_image, next_round, pending_rows, read_previews, review_keys,
                                   save_decision, saved_decisions, window)


class ReviewerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        image = Image.new("RGB", (100, 100), "yellow")
        image.save(self.root/"source.png")
        self.rows = []
        for i in range(2):
            item = dict(id=str(i), review="needs_human", task="ko_vqa", prompt="색을 설명해 주세요.",
                        answer="노란색", teacher_answer="노랗습니다.", image="source.png",image_sha256=image_hash(image))
            key = hashlib.sha256(json.dumps(item,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            self.rows.append(dict(item, review_key=key, decision="", reviewer="", confirmed_mode=""))
        (self.root/"review-requests.jsonl").write_text("".join(json.dumps(r)+"\n" for r in self.rows))
        self.keys = review_keys(self.rows)
        self.path = self.root/"review-decisions.jsonl"

    def test_real_verdict_only_and_safe_resume(self):
        saved = {}
        self.assertEqual(next_round(self.root, None, None)[0], self.path)
        for name, mode in (("", "freeform"), ("person", ""),("person","count")):
            with self.assertRaises(ValueError):
                save_decision(self.path,self.keys,saved,self.rows[0],name,mode,"accepted")
        self.assertFalse(self.path.exists())
        save_decision(self.path,self.keys,saved,self.rows[0],"A","freeform","accepted")
        resumed = saved_decisions(self.path,self.keys)
        self.assertEqual(resumed,saved)
        save_decision(self.path,self.keys,resumed,self.rows[1],"B","freeform","rejected")
        self.assertIsNone(next_round(self.root, None, None))
        with self.assertRaises(ValueError):
            save_decision(self.path,self.keys,saved,self.rows[1],"A","freeform","accepted")
        self.assertEqual([r["reviewer"] for r in read_rows(self.path)],["A","B"])

    def test_modified_image_and_response_are_detected(self):
        self.assertEqual(load_image(self.root,self.rows[0]).size,(100,100))
        Image.new("RGB",(100,100),"red").save(self.root/"source.png")
        with self.assertRaises(ValueError):
            load_image(self.root,self.rows[0])
        with self.assertRaises(ValueError):
            review_keys([dict(self.rows[0],teacher_answer="different")])

    def test_invalid_and_foreign_previews_leave_human_workflow_usable(self):
        path = self.root / "ai-previews.jsonl"
        self.assertEqual(read_previews(path,self.keys),{})
        k0,k1 = [r["review_key"] for r in self.rows]
        good = dict(review_key=k1,recommendation="uncertain",reason="이미지가 흐립니다.")
        conflict = dict(good, review_key=k0)
        records = [good, good, conflict, dict(conflict,recommendation="reject"),
                   dict(good,review_key="another round"), [], dict(good,recommendation="yes"),
                   dict(good,reason=None), dict(good,reason="English only")]
        path.write_bytes(b"bad json\n\xff\n"+b"".join(json.dumps(r).encode()+b"\n" for r in records))
        stderr=io.StringIO()
        with contextlib.redirect_stderr(stderr):
            preview = read_previews(path,self.keys)
        self.assertEqual(preview,{k1:("uncertain","이미지가 흐립니다.")})
        self.assertIn("충돌",stderr.getvalue())
        keys=["a", "b", "c", "d", "e", "f"]
        requests=[{"review_key":k} for k in keys]
        pending=pending_rows(requests, {"c":{}, "d":{}}, {"b":True,"c":True,"e":True})
        self.assertEqual([r["review_key"] for r in pending],["b","e","a","f"])
        self.assertEqual([r["review_key"] for r in pending_rows(requests,{}, {})], keys)
        self.assertFalse(self.path.exists())

    @unittest.skipUnless(os.environ.get("DISPLAY"),"Tk desktop integration requires a display")
    def test_gui_advice_first_and_only_human_decision_is_saved(self):
        import tkinter as tk
        from tkinter import ttk
        root=tk.Tk()
        try:
            key=self.rows[1]["review_key"]
            preview=self.root/"ai-previews.jsonl"
            preview.write_text(json.dumps(dict(review_key=key,recommendation="reject",
                                               reason="원천 정답과 대조해 주세요.",decision="rejected")))
            window(root,self.root,self.path,self.rows,{},self.keys,preview)
            root.update_idletasks()
            form=next(w for w in root.winfo_children() if isinstance(w,ttk.Frame))
            text=next(w for w in root.winfo_children() if isinstance(w,tk.Text))
            toggle=next(w for w in form.winfo_children() if isinstance(w,ttk.Checkbutton))
            mode=next(w for w in form.winfo_children() if isinstance(w,ttk.Combobox))
            reviewer=next(w for w in form.winfo_children() if type(w) is ttk.Entry)
            buttons={w["text"]:w for w in form.winfo_children() if isinstance(w,ttk.Button)}
            self.assertIn("거절 권고",text.get("1.0","end"))
            self.assertIn("원천 정답과 대조해 주세요.",text.get("1.0","end"))
            self.assertFalse(self.path.exists())
            self.assertEqual((mode.get(),reviewer.get()),("",""))
            toggle.invoke()
            self.assertNotIn("거절 권고",text.get("1.0","end"))
            toggle.invoke()
            reviewer.insert(0,"unit-test")
            mode.set("freeform")
            buttons["승인"].invoke()
            self.assertEqual(read_rows(self.path),[dict(review_key=key,reviewer="unit-test",confirmed_mode="freeform",
                                                       decision="accepted")])
            self.assertNotIn("AI 사전 의견", text.get("1.0","end"))
            self.assertEqual(mode.get(),"")
        finally:
            root.destroy()

    @unittest.skipUnless(os.environ.get("DISPLAY"),"Tk desktop integration requires a display")
    def test_gui_displays_original_and_saves_operator_input(self):
        import tkinter as tk
        from tkinter import ttk
        root=tk.Tk()
        try:
            saved={}
            window(root,self.root,self.path,self.rows,saved,self.keys)
            root.update_idletasks()
            details=next(w for w in root.winfo_children() if isinstance(w,tk.Text))
            self.assertIn(self.rows[0]["teacher_answer"],details.get("1.0","end"))
            form=next(w for w in root.winfo_children() if isinstance(w,ttk.Frame))
            buttons={w["text"]:w for w in form.winfo_children() if isinstance(w,ttk.Button)}
            buttons["원본 크기"].invoke()
            self.assertTrue(any(isinstance(w,tk.Toplevel) for w in root.winfo_children()))
            name=next(w for w in form.winfo_children() if type(w) is ttk.Entry)
            mode=next(w for w in form.winfo_children() if isinstance(w,ttk.Combobox))
            name.insert(0,"unit-test")
            mode.set("freeform")
            buttons["승인"].invoke()
            self.assertEqual(len(saved),1)
            self.assertEqual(mode.get(),"")
            mode.set("freeform")
            buttons["거절"].invoke()
            self.assertEqual([r["decision"] for r in read_rows(self.path)],["accepted","rejected"])
        finally:
            try:
                root.destroy()
            except tk.TclError:
                pass
