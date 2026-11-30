"""Review local CP-5 images and responses. Start from the laptop's graphical session."""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import unicodedata
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.imagenet100 import image_hash
from data.mm_questions import MODES, same_answer
from data.teacher import read_rows


def review_keys(requests):
    keys = []
    for row in requests:
        original = dict(row)
        for field in ("review_key", "decision", "reviewer", "confirmed_mode"):
            original.pop(field, None)
        key = hashlib.sha256(json.dumps(original, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if row["review"] != "needs_human" or key != row["review_key"]:
            raise ValueError(f"요청과 생성 기록이 일치하지 않습니다. {row['id']}")
        keys.append(key)
    if len(keys) != len(set(keys)):
        raise ValueError("검수 요청 키가 중복되었습니다.")
    return set(keys)


AI_RECOMMENDATIONS = {"accept":"승인 권고", "reject":"거절 권고", "uncertain":"판단 유보"}


def read_previews(path, expected):
    """Read advisory text only; ignore unrelated, invalid or conflicting entries."""
    if path is None:
        return {}
    previews, conflicts = {}, set()
    invalid = 0
    try:
        with path.open("rb") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    key, recommendation, reason = item["review_key"], item["recommendation"], item["reason"]
                    if not isinstance(key, str) or key not in expected:
                        continue
                    if not isinstance(recommendation, str) or recommendation not in AI_RECOMMENDATIONS:
                        raise ValueError("unknown recommendation")
                    if not isinstance(reason, str):
                        raise ValueError("missing reason")
                    reason = unicodedata.normalize("NFC", reason.strip())
                    reason.encode("utf8")
                    if ("\x00" in reason or not any("가" <= c <= "힣" for c in reason)):
                        raise ValueError("missing Korean reason")
                except (KeyError, TypeError, ValueError):
                    invalid += 1
                    continue
                note = recommendation, reason
                if key in previews and previews[key] != note:
                    conflicts.add(key)
                previews[key] = note
    except FileNotFoundError:
        return {}
    except OSError as exc:
        print(f"AI 사전 의견을 읽을 수 없습니다. {exc}", file=sys.stderr)
        return {}
    for key in conflicts:
        del previews[key]
    if invalid or conflicts:
        print(f"AI 사전 의견에서 형식 오류 {invalid}행과 의견이 충돌하는 문항 {len(conflicts)}건을 제외했습니다.", file=sys.stderr)
    return previews


def pending_rows(requests, saved, previews):
    remaining = [r for r in requests if r["review_key"] not in saved]
    return sorted(remaining, key=lambda r: r["review_key"] not in previews)


def saved_decisions(path, expected):
    rows = read_rows(path) if path.is_file() else []
    by_key = {}
    for row in rows:
        key = row["review_key"]
        if (key in by_key or key not in expected or row.get("confirmed_mode") not in MODES
                or row.get("decision") not in ("accepted", "rejected") or not row.get("reviewer", "").strip()):
            raise ValueError(f"기존 검수 결과를 확인하세요. {path}")
        by_key[key] = row
    return by_key


def save_decision(path, expected, saved, row, reviewer, mode, decision):
    if not reviewer.strip() or mode not in MODES or decision not in ("accepted", "rejected"):
        raise ValueError("검수자 이름과 확인한 질문 유형을 입력하세요.")
    key = row["review_key"]
    if key not in expected or key in saved or saved_decisions(path, expected) != saved:
        raise ValueError("다른 곳에서 결과가 변경되었습니다. 창을 닫고 다시 여세요.")
    if decision == "accepted" and mode != "freeform" and not same_answer(mode, row["prompt"], row["answer"], row["teacher_answer"]):
        raise ValueError("선택한 질문 유형의 원천 정답과 Teacher 응답이 일치하지 않습니다.")
    verdict = dict(review_key=key, decision=decision, reviewer=reviewer.strip(), confirmed_mode=mode)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            for item in (*saved.values(), verdict):
                out.write(json.dumps(item, ensure_ascii=False)+"\n")
            out.flush()
            os.fsync(out.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    saved[key] = verdict


def load_image(data, row):
    with Image.open(data / row["image"]) as source:
        if image_hash(source) != row["image_sha256"]:
            raise ValueError(f"이미지 RGB 해시가 다릅니다. {row['id']}")
        return source.convert("RGB")


def window(app, data, path, requests, saved, keys, preview_path=None):
    import tkinter as tk
    from tkinter import messagebox, ttk
    from PIL import ImageTk
    app.title("Mini-Motif-VL · Teacher 응답 검수")
    app.geometry("1050x700")
    app.columnconfigure(0, weight=1)
    app.columnconfigure(1, weight=1)
    app.rowconfigure(1, weight=1)
    status = ttk.Label(app)
    status.grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=6)
    picture = ttk.Label(app, anchor="center")
    picture.grid(row=1, column=0, sticky="nsew", padx=8)
    details = tk.Text(app, width=46, height=18, wrap="word", padx=10, pady=10)
    details.grid(row=1, column=1, sticky="nsew")
    scrollbar = ttk.Scrollbar(app, command=details.yview)
    scrollbar.grid(row=1, column=2, sticky="ns")
    details.configure(yscrollcommand=scrollbar.set)
    details.tag_configure("heading", foreground="#13586a", spacing1=10)
    form = ttk.Frame(app, padding=10)
    form.grid(row=2, column=0, columnspan=3, sticky="ew")
    ttk.Label(form, text="검수자").grid(row=0, column=0, padx=4)
    reviewer = tk.StringVar()
    ttk.Entry(form, textvariable=reviewer, width=16).grid(row=0, column=1)
    ttk.Label(form, text="확인한 질문 유형").grid(row=0, column=2, padx=6)
    mode = tk.StringVar()
    ttk.Combobox(form, textvariable=mode, values=MODES, width=11, state="readonly").grid(row=0, column=3)
    previews = read_previews(preview_path, keys)
    show_advice = tk.BooleanVar(value=True)
    pending = iter(pending_rows(requests, saved, previews))
    current = None
    full_image = None

    def original():
        if full_image is None:
            return
        view = tk.Toplevel(app)
        view.title(current["id"])
        canvas = tk.Canvas(view, width=min(900,full_image.width), height=min(650,full_image.height))
        xbar = ttk.Scrollbar(view, orient="horizontal", command=canvas.xview)
        ybar = ttk.Scrollbar(view, command=canvas.yview)
        canvas.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        xbar.grid(row=1, column=0, sticky="ew")
        ybar.grid(row=0, column=1, sticky="ns")
        view.rowconfigure(0, weight=1)
        view.columnconfigure(0, weight=1)
        canvas.photo = ImageTk.PhotoImage(full_image, master=view)
        canvas.create_image(0, 0, anchor="nw", image=canvas.photo)
        canvas.configure(scrollregion=(0,0,full_image.width,full_image.height))

    def advance():
        nonlocal current, full_image
        current = next(pending, None)
        if current is None:
            app.destroy()
            return
        full_image = load_image(data, current)
        preview = full_image.copy()
        preview.thumbnail((500, 535), Image.Resampling.LANCZOS)
        picture.photo = ImageTk.PhotoImage(preview, master=app)
        picture.configure(image=picture.photo)
        status.configure(text=f"{path.parent.name}  ·  검수 완료 {len(saved)} / {len(keys)}  ·  {current['task']}")
        mode.set("")
        show_details()

    def show_details():
        details.configure(state="normal")
        details.delete("1.0", "end")
        for label, field in (("원천 질문", "prompt"), ("원천 정답", "answer"), ("Teacher 응답", "teacher_answer")):
            details.insert("end", label+"\n", "heading")
            details.insert("end", current[field]+"\n")
        preview = previews.get(current["review_key"])
        if show_advice.get() and preview is not None:
            suggestion, reason = preview
            details.insert("end", "AI 사전 의견 · 참고용\n", "heading")
            details.insert("end", AI_RECOMMENDATIONS[suggestion]+"\n"+reason+"\n")
        details.configure(state="disabled")
        details.yview_moveto(0)

    def submit(decision):
        try:
            save_decision(path, keys, saved, current, reviewer.get(), mode.get(), decision)
        except (OSError, ValueError) as exc:
            messagebox.showerror("검수 결과 확인", str(exc), parent=app)
            return
        try:
            advance()
        except (OSError, ValueError) as exc:
            messagebox.showerror("다음 이미지 확인", str(exc), parent=app)
            app.destroy()

    ttk.Button(form, text="승인", command=lambda: submit("accepted")).grid(row=0, column=4,padx=6)
    ttk.Button(form, text="거절", command=lambda: submit("rejected")).grid(row=0, column=5,padx=4)
    ttk.Button(form, text="원본 크기", command=original).grid(row=0, column=6,padx=4)
    ttk.Label(form, text="이미지와 원천 정답을 대조해 오답·환각·형식 오류를 거절하세요. "
                         "freeform 서술형 · ocr 문자 판독 · count 수량 · choice 선택형").grid(
        row=1, column=0, columnspan=7, sticky="w", pady=(8,0))
    if previews:
        ttk.Checkbutton(form,text="AI 사전 의견 표시",variable=show_advice,command=show_details).grid(
            row=0, column=7, padx=4)
    advance()


def next_round(teacher, folder, override):
    folders = [folder] if folder else [teacher, *sorted(teacher.glob("round-*"))]
    for stage in folders:
        requests = stage / "review-requests.jsonl"
        if not requests.is_file():
            continue
        path = override if override and stage.resolve() == teacher.resolve() else stage / "review-decisions.jsonl"
        rows = read_rows(requests)
        keys = review_keys(rows)
        if len(saved_decisions(path, keys)) != len(keys):
            return path, rows, keys
    return None


def main():
    import tkinter as tk
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(os.environ.get("MM", ROOT/"data-cache/multimodal")))
    cli.add_argument("--teacher", type=Path, default=Path(os.environ.get("VLM_RUNS", ROOT/"runs/vlm-series-20261128"))/"teacher")
    cli.add_argument("--folder", type=Path, help="review a specific initial or replacement folder")
    args = cli.parse_args()
    override = os.environ.get("TEACHER_REVIEWS")
    found = next_round(args.teacher, args.folder, Path(override) if override else None)
    if not found:
        print(f"현재 검수 대기 문항이 없습니다. 요청 위치 {args.folder or args.teacher}")
        return
    path, rows, keys = found
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name+".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = saved_decisions(path, keys)
        try:
            app = tk.Tk()
        except tk.TclError as exc:
            raise SystemExit("검수 대기 문항이 있습니다. 노트북의 그래픽 데스크톱 터미널에서 같은 명령을 실행하세요.") from exc
        window(app, args.data, path, rows, saved, keys, args.teacher / "ai-previews.jsonl")
        app.mainloop()
        print(f"검수 완료 {len(saved)}/{len(keys)}  {path}")
        if len(saved) == len(keys):
            print("추가 생성 문항이 준비되면 같은 명령으로 다음 라운드를 열 수 있습니다.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc))
