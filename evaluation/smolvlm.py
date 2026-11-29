"""Greedy native-processor SmolVLM-256M reference generation."""
import time

import torch
from transformers import AutoConfig, AutoProcessor, Idefics3ForConditionalGeneration

from demo.generate import ContextOverflow, time_model_generation, timed_generation
from evaluation.reference_models import SMOL, SMOL_REVISION


class SmolGenerator:
    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(SMOL, revision=SMOL_REVISION)
        self.config = AutoConfig.from_pretrained(SMOL, revision=SMOL_REVISION)
        self.model = Idefics3ForConditionalGeneration.from_pretrained(
            SMOL, revision=SMOL_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(self.device).eval().requires_grad_(False)
        self.limit = self.config.text_config.max_position_embeddings

    @timed_generation
    @torch.inference_mode()
    def answer(self, image, prompt, limit):
        preprocessing_start = time.perf_counter()
        if limit < 1:
            raise ValueError("generation limit must be positive")
        conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        batch = self.processor(text=text, images=[image.convert("RGB")], return_tensors="pt")
        count = batch.input_ids.shape[1]
        stats = dict(input_positions=count, visual_positions=int((batch.input_ids==self.config.image_token_id).sum()),
                     native_context=self.limit, frames=batch.pixel_values.size(1),
                     local_crops=batch.pixel_values.size(1) - 1, global_frames=1,
                     processor_image_hw=list(batch.pixel_values.shape[-2:]), original_wh=list(image.size), max_new_tokens=limit)
        stats["preprocessing_wall_seconds"] = time.perf_counter() - preprocessing_start
        if count + limit > self.limit:
            raise ContextOverflow(stats)
        batch = batch.to(self.device)
        batch["pixel_values"] = batch.pixel_values.to(torch.bfloat16)
        with time_model_generation(self.device, stats):
            generated = self.model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=limit)
        tokens = generated[:, count:]
        stats["generated_positions"] = tokens.size(1)
        answer = self.processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return answer, stats
