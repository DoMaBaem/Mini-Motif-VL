"""Generate a response to an image and a prompt from a trained CP-3/4/5 student."""
import argparse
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
    pass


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

    @torch.inference_mode()
    def answer_with_stats(self,image,prompt,limit=64):
        special = self.tokenizer.token_to_id
        prefix = [special("<BOS>"), special("<IMAGE>")]
        suffix = [special("<USER>"), *self.tokenizer.encode(prompt).ids, special("<ASSISTANT>")]
        if limit < 1 or len(prefix) + 49 + len(suffix) + limit > 512:
            raise ContextOverflow("prompt and requested generation exceed the 512-position context")
        lang = self.model.language
        def embed(ids):
            return lang.embedding(torch.tensor([ids],device=self.device))
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=="cuda"):
            visual = self.model.connector(self.model.vision(pixels(image)[None].to(self.device)))
            x = torch.cat((embed(prefix),visual,embed(suffix)),dim=1)
            answer = []
            for _ in range(limit):
                logits,_,_ = lang(x)
                token = int(logits[0,-1].argmax())
                if token == special("<EOS>"):
                    break
                answer.append(token)
                x = torch.cat((x,embed([token])),dim=1)
        return self.tokenizer.decode(answer), dict(input_positions=len(prefix)+49+len(suffix), visual_positions=49,
            native_context=512, frames=1, processor_image_hw=[224,224], original_wh=list(image.size),
            generated_positions=len(answer) + int(token == special("<EOS>")))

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
