"""Generate a response to an image and a prompt from a trained CP-3/4/5 student."""
import argparse
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import torch
from PIL import Image
from tokenizers import Tokenizer

from data.language import file_hash
from data.multimodal import pixels
from models.decoder import Decoder
from models.vision import VisionEncoder
from models.vlm import Student
from training.candidates import from_checkpoint
from training.config import VISION_VARIANTS
from training.multimodal import load


class ContextOverflow(ValueError):
    def __init__(self, stats):
        self.stats = {**stats, "generated_positions": 0}
        super().__init__(f"{stats['input_positions']} input + {stats['max_new_tokens']} response "
                         f"positions > {stats['native_context']}")


def timed_generation(method):
    """Synchronized batch-one latency from PIL/prompt preprocessing through decoded output."""
    @wraps(method)
    def measured(self, *args, **kwargs):
        gpu = self.device.type == "cuda"
        if gpu:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        stats = None
        try:
            answer, stats = method(self, *args, **kwargs)
        except ContextOverflow as exc:
            stats = exc.stats
            raise
        finally:
            if gpu:
                torch.cuda.synchronize(self.device)
            seconds = time.perf_counter() - start
            if stats is not None:
                stats.setdefault("model_wall_seconds", None)
                stats.setdefault("cuda_elapsed_ms", None)
                stats.update(generation_wall_seconds=seconds,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device) if gpu else None,
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device) if gpu else None)
        return answer, stats
    return measured


@contextmanager
def time_model_generation(device, stats):
    """Time vision and autoregression on resident inputs, before text decoding."""
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.synchronize(device)
        stream = torch.cuda.current_stream(device)
        first = torch.cuda.Event(enable_timing=True)
        last = torch.cuda.Event(enable_timing=True)
        first.record(stream)
    start = time.perf_counter()
    yield
    if gpu:
        last.record(stream)
        last.synchronize()
    stats["model_wall_seconds"] = time.perf_counter() - start
    stats["cuda_elapsed_ms"] = first.elapsed_time(last) if gpu else None


class Generator:
    def __init__(self, checkpoint, tokenizer, device):
        saved = load(checkpoint)
        if (not saved["complete"] or saved["stage"] not in ("joint","sft","kd","extra_sft")
                or saved["tokenizer"] != file_hash(tokenizer)):
            raise ValueError("expected completed CP-3/4/5 with matching tokenizer")
        self.device = torch.device(device)
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        config = from_checkpoint(saved["vision_config"]) if "vision_config" in saved else VISION_VARIANTS[saved["variant"]]
        self.model = Student(VisionEncoder(config,42,False),Decoder())
        self.model.vision.post_multiplier = saved["post_multiplier"]
        self.model.load_state_dict(saved["model"])
        self.model.to(self.device).eval()

    @timed_generation
    @torch.inference_mode()
    def answer_with_stats(self,image,prompt,limit=64):
        preprocessing_start = time.perf_counter()
        special = self.tokenizer.token_to_id
        prefix = [special("<BOS>"), special("<IMAGE>")]
        suffix = [special("<USER>"), *self.tokenizer.encode(prompt).ids, special("<ASSISTANT>")]
        if limit < 1:
            raise ValueError("generation limit must be positive")
        stats = dict(input_positions=len(prefix) + 49 + len(suffix), visual_positions=49, native_context=512,
                     frames=1, local_crops=0, global_frames=1, processor_image_hw=[224, 224], original_wh=list(image.size), max_new_tokens=limit)
        if stats["input_positions"] + limit > stats["native_context"]:
            stats["preprocessing_wall_seconds"] = time.perf_counter() - preprocessing_start
            raise ContextOverflow(stats)
        image_cpu = pixels(image)[None]
        prefix_ids = torch.tensor([prefix])
        suffix_ids = torch.tensor([suffix])
        eos_id = special("<EOS>")
        stats["preprocessing_wall_seconds"] = time.perf_counter() - preprocessing_start
        image_tensor = image_cpu.to(self.device)
        prefix_ids, suffix_ids = prefix_ids.to(self.device), suffix_ids.to(self.device)
        lang = self.model.language
        with time_model_generation(self.device, stats), torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            visual = self.model.connector(self.model.vision(image_tensor))
            x = torch.cat((lang.embedding(prefix_ids), visual, lang.embedding(suffix_ids)), dim=1)
            answer = []
            for position in range(limit):
                logits, _, _ = lang(x)
                token_id = logits[0, -1].argmax().view(1, 1)
                token = int(token_id.item())
                if token == eos_id:
                    break
                answer.append(token)
                if position + 1 < limit:
                    x = torch.cat((x, lang.embedding(token_id)), dim=1)
        stats["generated_positions"] = len(answer) + int(token == eos_id)
        return self.tokenizer.decode(answer), stats

    def answer(self, image, prompt, limit=64):
        return self.answer_with_stats(image, prompt, limit)[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","tokenizer","image"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--prompt",required=True)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    generate = Generator(args.checkpoint,args.tokenizer,args.device)
    with Image.open(args.image) as img:
        print(generate.answer(img,args.prompt))
