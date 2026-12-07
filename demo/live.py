"""Stream answers and Korean explanations from the selected Qwen exam adapter."""
import argparse
import json
from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from time import perf_counter

from flask import Flask, Response, abort, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from transformers import TextStreamer
import yaml

from data.language import file_hash
from evaluation.csat_external import MODELS, NativeContextOverflow, NativeGenerator
from training.exam_rationale import GENERATION_LIMIT
from training.exam_sft import DEFAULT_CONFIG
from training.external_exam_lora import install, restore

QWEN_REPORT = Path("results/csat-rationale-20261207/report.json")
QWEN_RUN = Path("runs/csat-rationale-20261207/qwen")
FORMAT = ("첫 줄에 '정답: ' 뒤에 선택지 번호 또는 단답형 답을 쓰세요. "
          "다음 줄에 '풀이: ' 뒤에 근거를 들어 한국어로 설명하세요.")


class QwenStream(TextStreamer):
    def __init__(self, tokenizer, on_text):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True,
                         clean_up_tokenization_spaces=False)
        self.response = ""
        self.on_text = on_text

    def on_finalized_text(self, text, stream_end=False):
        if text:
            self.response += text
            self.on_text(self.response)


def load_generator():
    report = json.loads(QWEN_REPORT.read_text())
    adapter = QWEN_RUN / f"adapter-{report['selected']}.pt"
    if list(MODELS["qwen"]) != report["model"]["model"] or file_hash(adapter) != report["adapter_sha256"]:
        raise ValueError("Qwen base/adapter verification failed")
    generator = NativeGenerator("qwen", torch.device("cuda"), torch.bfloat16, from_cached_revision=True)
    params = install(generator, "qwen", yaml.safe_load(DEFAULT_CONFIG.read_text())["model"]["adapter"])
    restore(params, torch.load(adapter, map_location="cpu", weights_only=True))
    generator.model.eval()
    generator.generation_limit = GENERATION_LIMIT
    return generator


def conversation(history, question):
    messages = []
    for idx, (prompt, answer) in enumerate([*history, (question, None)]):
        content = [{"type": "image"}] if idx == 0 else []
        content.append({"type": "text", "text": prompt + "\n" + FORMAT})
        messages.append({"role": "user", "content": content})
        if answer is not None:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 17 * 1024 * 1024
    generator, guard = None, Lock()

    @app.get("/")
    def home():
        return render_template("live.html")

    @app.post("/infer")
    def infer():
        question = request.form.get("prompt", "").strip()
        if not 0 < len(question) <= 4096:
            abort(400, "질문을 1–4096자 이내로 입력해 주세요.")
        try:
            history = json.loads(request.form.get("history", "[]"))
        except (ValueError, RecursionError):
            abort(400, "대화 기록을 읽을 수 없습니다.")
        if (not isinstance(history, list) or len(history) > 32
                or any(not isinstance(pair, list) or len(pair) != 2 or
                       any(not isinstance(v, str) or len(v) > 4096 for v in pair) for pair in history)):
            abort(400, "새 문제로 대화를 시작해 주세요.")
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            abort(400, "문제 이미지를 첨부해 주세요.")
        try:
            with Image.open(upload.stream) as src:
                if src.format not in {"PNG", "JPEG", "WEBP"} or src.width * src.height > 16_000_000:
                    abort(400, "16메가픽셀 이하의 PNG, JPEG, WebP 이미지를 선택해 주세요.")
                image = ImageOps.exif_transpose(src).convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            abort(400, "이미지를 열 수 없습니다.")
        if not guard.acquire(blocking=False):
            image.close()
            abort(409, "다른 요청을 처리 중입니다. 잠시 뒤 다시 보내 주세요.")
        events = Queue()

        def run():
            nonlocal generator
            try:
                if generator is None:
                    events.put({"event": "status", "message": "모델을 불러오는 중…"})
                    generator = load_generator()
                events.put({"event": "status", "message": "문제를 읽고 답변하는 중…"})
                start = perf_counter()
                with torch.inference_mode():
                    inputs = generator.conversation_inputs(image, conversation(history, question))
                    streamer = QwenStream(generator.processor.tokenizer,
                                          lambda s: events.put({"event": "text", "text": s}))
                    answer, stats = generator.prediction(inputs, streamer=streamer)
                events.put(dict(event="done", text=answer, tokens=stats["generated_tokens"],
                                seconds=round(perf_counter() - start, 3),
                                at_limit=stats["generated_tokens"] >= GENERATION_LIMIT))
            except NativeContextOverflow:
                events.put({"event": "error", "message": "대화가 너무 깁니다. 새 문제로 시작해 주세요."})
            except Exception:
                app.logger.exception("Exam chat inference failed")
                events.put({"event": "error", "message": "추론에 실패했습니다. 다시 시도해 주세요."})
            finally:
                image.close()
                guard.release()
                events.put(None)

        Thread(target=run, daemon=True).start()

        def stream():
            for event in iter(events.get, None):
                yield json.dumps(event, ensure_ascii=False) + "\n"

        return Response(stream(), mimetype="application/x-ndjson",
                        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5057)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    create_app().run(host=args.host, port=args.port, threaded=True, use_reloader=False)
