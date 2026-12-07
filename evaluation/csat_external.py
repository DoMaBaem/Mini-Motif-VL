"""Generate zero-shot CSAT predictions with pinned external checkpoints."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from contextlib import closing


# Smol and Qwen use the same commits as the repository's visual reference and CP-5 teacher.
MODELS = {
    "smol": ("HuggingFaceTB/SmolVLM-256M-Instruct", "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
             "Idefics3ForConditionalGeneration"),
    "varco": ("NCSOFT/VARCO-VISION-2.0-1.7B", "ed09f37445518b1564d1ef3c6e26fbd7c1b2c818",
              "LlavaOnevisionForConditionalGeneration"),
    "qwen": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203",
             "Qwen3VLForConditionalGeneration"),
}
MAX_NEW_TOKENS = 8


class NativeContextOverflow(Exception):
    pass


class NativeGenerator:
    def __init__(self, key, device, dtype, *, from_cached_revision=False):
        import torch
        import transformers

        repo, revision, model_class = MODELS[key]
        if from_cached_revision:
            from huggingface_hub import snapshot_download
            repo = snapshot_download(repo, revision=revision, local_files_only=True)
        self.device = device
        self.dtype = dtype
        self.processor = transformers.AutoProcessor.from_pretrained(repo, revision=revision)
        self.model = getattr(transformers, model_class).from_pretrained(
            repo, revision=revision, dtype=dtype, attn_implementation="sdpa",
        ).to(device).eval()
        self.generation_limit = MAX_NEW_TOKENS
        self.context = self.model.config.text_config.max_position_embeddings
        self.inference_mode = torch.inference_mode

    def inputs(self, image, prompt):
        conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        return self.conversation_inputs(image, conversation)

    def conversation_inputs(self, image, conversation):
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        batch = self.processor(text=text, images=[image], return_tensors="pt")
        # BatchFeature.to casts floating image tensors and preserves integer token IDs and grid shapes.
        inputs = batch.to(self.device, self.dtype)
        count = inputs["input_ids"].shape[-1]
        if count + self.generation_limit > self.context:
            raise NativeContextOverflow(f"{count} prompt tokens + {self.generation_limit} exceed {self.context}")
        return inputs

    def prediction(self, inputs, **generation_options):
        count = inputs["input_ids"].shape[-1]
        with self.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=self.generation_limit, **generation_options)
        response = output[:, count:]
        prediction = self.processor.batch_decode(response, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return prediction, {"input_tokens": count, "generated_tokens": response.shape[-1]}

    def answer(self, image, prompt):
        prediction, stats = self.prediction(self.inputs(image, prompt))
        return prediction, {**stats, "source_image_wh": list(image.size)}


def _resume(stream, expected_ids):
    """A durable newline commits a row. Recover only an interrupted final append."""
    completed = 0
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.endswith(b"\n"):
            stream.truncate(offset)
            stream.seek(offset)
            break
        row = json.loads(line)
        status = row.get("status")
        if (completed >= len(expected_ids) or row.get("id") != expected_ids[completed]
                or status not in ("ok", "inference_error", "context_overflow")
                or "prediction" not in row
                or (status == "ok" and not isinstance(row["prediction"], str))
                or (status != "ok" and row["prediction"] is not None)):
            raise ValueError(f"Invalid or out-of-order existing prediction at line {completed + 1}")
        completed += 1
    return completed


def run(dataset, output, manifest, make_generator):
    from evaluation.artifacts import atomic_json

    output.mkdir(parents=True, exist_ok=True)
    # An exclusive SQLite lock is released by the OS even when the process dies mid-row.
    with closing(sqlite3.connect(output / ".run-lock.sqlite3", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        info = output / "manifest.json"
        predictions = output / "predictions.jsonl"
        if info.exists():
            if json.loads(info.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Resume manifest mismatch. Choose another output directory for a different run.")
        else:
            if predictions.exists():
                raise ValueError("Predictions have no matching run manifest")
            atomic_json(info, manifest)
        ids = [row["id"] for row in dataset.rows]
        # A corrupt release is a setup error. Check it before treating a row as an attempted question.
        dataset.verify_assets()
        with predictions.open("a+b") as stream:
            stream.seek(0)
            completed = _resume(stream, ids)
            if completed == len(ids):
                return
            generator = make_generator()
            for index in range(completed, len(ids)):
                row = dataset.rows[index]
                start = time.perf_counter()
                item = {"id": row["id"], "prediction": None}
                with dataset.load_image(index) as image:
                    try:
                        answer, stats = generator.answer(image, row["prompt"])
                        item.update(status="ok", prediction=answer, **stats)
                    except (NativeContextOverflow, RuntimeError, ValueError, FloatingPointError) as exc:
                        status = "context_overflow" if isinstance(exc, NativeContextOverflow) else "inference_error"
                        item.update(status=status, error=f"{type(exc).__name__}: {exc}")
                item["wall_seconds"] = time.perf_counter() - start
                stream.write((json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
                print(f"{index + 1}/{len(ids)} {item['id']} {item['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing dataset/ and images/")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="One directory per model and split")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    import PIL
    import torch
    import transformers
    from data import csat

    device = torch.device(args.device)
    gpu = None
    dtype = torch.float32
    if device.type == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("CUDA BF16 execution is unavailable. Use a BF16-capable GPU or --device cpu.")
        dtype = torch.bfloat16
        gpu = torch.cuda.get_device_name(device)
    dataset = csat.ExamDataset(args.root, args.split)
    repo, revision, model_class = MODELS[args.model]
    manifest = {
        "model": repo, "revision": revision, "model_class": model_class,
        "split": args.split, "split_sha256": dataset.digest, "items": len(dataset),
        "prompt": "record.prompt", "image": "ordered parts composed at source resolution; native processor",
        "max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "num_beams": 1,
        "device": str(device), "gpu": gpu, "cuda": torch.version.cuda, "dtype": str(dtype),
        "attention": "sdpa", "torch": str(torch.__version__), "transformers": transformers.__version__,
        "pillow": PIL.__version__,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "loader_sha256": hashlib.sha256(Path(csat.__file__).read_bytes()).hexdigest(),
    }
    run(dataset, args.output, manifest, lambda: NativeGenerator(args.model, device, dtype))


if __name__ == "__main__":
    main()
