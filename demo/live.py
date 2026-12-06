"""Local Flask presentation of the general C4 and exam-adapted Qwen models."""
import argparse
import gc
from io import BytesIO
import json
from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from time import perf_counter

from flask import Flask, Response, abort, render_template, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from transformers import TextStreamer
import yaml

from data.csat import ExamDataset
from data.imagenet100 import image_hash
from data.language import file_hash
from demo.generate import ContextOverflow, Generator
from evaluation.csat_external import MODELS, NativeContextOverflow, NativeGenerator
from training.exam_rationale import GENERATION_LIMIT, attach_release, parse_response
from training.exam_sft import DEFAULT_CONFIG
from training.external_exam_lora import install, restore

GENERAL = Path("results/final-evaluation/demo.json")
QWEN_REPORT = Path("results/csat-rationale-20261207/report.json")
QWEN_RUN = Path("runs/csat-rationale-20261207/qwen")
TOKENIZER = Path("data-cache/tokenizers-200m/super32/tokenizer.json")
ARCHIVE = Path("data-cache/csat_vlm_answer_and_rationale_1950.zip")
LABELS = {"c4": "Mini-Motif-VL C4 · CP-5 Full SFT", "qwen": "Qwen3-VL-2B · 기출 정답·풀이 LoRA"}
GENERAL_TITLES = {"en_vqa": "말 사진 · 행동 질문", "ko_caption": "한국어 장면 묘사",
                  "en_caption": "영어 장면 묘사", "ko_vqa": "한국어 시각 질문",
                  "docvqa": "문서 읽기", "textvqa": "장면 속 글자 읽기"}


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


class Inference:
    def __init__(self):
        self.key = None
        self.generator = None

    def load(self, key):
        if self.key == key:
            return
        self.key = self.generator = None
        gc.collect()
        torch.cuda.empty_cache()
        if key == "c4":
            selected = json.loads(GENERAL.read_text())["selection"]
            cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())["model"]
            checkpoint = Path(selected["checkpoint"])
            if (file_hash(checkpoint) != selected["sha256"] or selected["sha256"] != cfg["checkpoint_sha256"]
                    or file_hash(TOKENIZER) != cfg["tokenizer_sha256"]):
                raise ValueError("C4 checkpoint/tokenizer verification failed")
            generator = Generator(checkpoint, TOKENIZER, "cuda")
        else:
            report = json.loads(QWEN_REPORT.read_text())
            adapter = QWEN_RUN / f"adapter-{report['selected']}.pt"
            if list(MODELS["qwen"]) != report["model"]["model"] or file_hash(adapter) != report["adapter_sha256"]:
                raise ValueError("Qwen base/adapter verification failed")
            generator = NativeGenerator("qwen", torch.device("cuda"), torch.bfloat16, from_cached_revision=True)
            params = install(generator, "qwen", yaml.safe_load(DEFAULT_CONFIG.read_text())["model"]["adapter"])
            restore(params, torch.load(adapter, map_location="cpu", weights_only=True))
            generator.model.eval()
            generator.generation_limit = GENERATION_LIMIT
        self.key, self.generator = key, generator

    @torch.inference_mode()
    def predict(self, key, image, prompt, on_text):
        if key == "c4":
            answer, stats = self.generator.answer_with_stats(image, prompt, on_text=on_text)
            return answer, stats["generated_positions"]
        streamer = QwenStream(self.generator.processor.tokenizer, on_text)
        inputs = self.generator.inputs(image, prompt)
        answer, stats = self.generator.prediction(inputs, streamer=streamer)
        return answer, stats["generated_tokens"]


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    examples = json.loads(GENERAL.read_text())["examples"]
    exam = ExamDataset("data-cache/csat-2022-2026", "test")
    attach_release(exam, ARCHIVE, "test")
    exam_index = {r["id"]: i for i, r in enumerate(exam.rows)}
    defaults = {"c4": "en_vqa", "qwen": "2026_06_math_common_01"}
    engine, guard = Inference(), Lock()

    def row_for(model, item):
        if model == "c4" and item in examples:
            return examples[item]
        if model == "qwen" and item in exam_index:
            return exam.rows[exam_index[item]]
        abort(404)

    def sample_image(model, item, row):
        if model == "qwen":
            return exam.load_image(exam_index[item])
        with Image.open(Path("data-cache/multimodal") / row["image"]) as src:
            if image_hash(src) != row["image_sha256"]:
                raise ValueError("C4 example image checksum mismatch")
            return src.convert("RGB")

    @app.get("/")
    def home():
        model = request.args.get("model", "c4")
        if model not in LABELS:
            abort(404)
        item = request.args.get("item", defaults[model])
        row = row_for(model, item)
        options = GENERAL_TITLES.items() if model == "c4" else ((k, k) for k in exam_index)
        return render_template("live.html", model=model, item=item, options=options,
                               prompt=row["prompt"], labels=LABELS)

    @app.get("/images/<model>/<item>")
    def image(model, item):
        row = row_for(model, item)
        buf = BytesIO()
        with sample_image(model, item, row) as src:
            src.save(buf, format="PNG")
        buf.seek(0)
        return send_file(buf, mimetype="image/png")

    @app.post("/infer")
    def infer():
        model, item = request.form.get("model"), request.form.get("item")
        row = row_for(model, item)
        prompt = request.form.get("prompt", "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not prompt or len(prompt) > 4096:
            abort(400, "질문을 1–4096자 이내로 입력하세요.")
        upload = request.files.get("image")
        custom = bool(upload and upload.filename)
        if custom:
            try:
                with Image.open(upload.stream) as src:
                    if src.format not in {"PNG", "JPEG", "WEBP"} or src.width * src.height > 16_000_000:
                        abort(400, "16메가픽셀 이하의 PNG, JPEG, WebP를 선택하세요.")
                    image = ImageOps.exif_transpose(src).convert("RGB")
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                abort(400, "이미지를 열 수 없습니다.")
        else:
            image = sample_image(model, item, row)
        if not guard.acquire(blocking=False):
            image.close()
            abort(409, "다른 추론이 진행 중입니다.")
        events = Queue()

        def run():
            try:
                events.put({"event": "status", "message": "모델 준비 중"})
                engine.load(model)
                start = perf_counter()
                events.put({"event": "status", "message": "GPU에서 생성 중"})
                answer, tokens = engine.predict(model, image, prompt,
                    lambda partial: events.put({"event": "text", "text": partial}))
                result = dict(event="done", text=answer, tokens=tokens,
                              seconds=round(perf_counter() - start, 3), model=LABELS[model],
                              device=torch.cuda.get_device_name())
                if not custom and prompt == row["prompt"].strip():
                    if model == "qwen":
                        parsed, _ = parse_response(answer, row["answer_type"])
                        result["reference"] = "공식 답 " + " / ".join(row["accepted_answers"])
                        result["grade"] = ("형식 오류" if parsed is None else
                                           "정답" if parsed in row["accepted_answers"] else "오답")
                    else:
                        result["reference"] = "참조 응답 · " + row["reference"]
                events.put(result)
            except (ContextOverflow, NativeContextOverflow):
                events.put({"event": "error", "message": "모델의 문맥 한도를 넘었습니다. 입력을 줄여 주세요."})
            except Exception:
                app.logger.exception("Live inference failed for %s", model)
                events.put({"event": "error", "message": "추론에 실패했습니다. 서버 로그를 확인하세요."})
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
    create_app().run(host="127.0.0.1", port=parser.parse_args().port, threaded=True, use_reloader=False)
