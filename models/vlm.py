"""Student VLM with a 2x2 spatial connector and continuous decoder positions."""
import torch
from torch import nn
from torch.nn import functional as F

from models.decoder import Decoder
from models.lora import LoRALinear
from models.vision import VisionEncoder, seeded_generator


class Connector(nn.Module):
    def __init__(self, seed=42):
        super().__init__()
        self.merge = nn.Linear(1536, 768)
        self.out = nn.Linear(768, 768)
        for name, layer in self.named_children():
            nn.init.xavier_uniform_(layer.weight, generator=seeded_generator(seed, f"connector.{name}"))
            nn.init.zeros_(layer.bias)

    @staticmethod
    def patches(tokens):
        if tokens.ndim != 3 or tokens.shape[1:] != (196, 384):
            raise ValueError("expected 196 row-major patch embeddings of width 384")
        grid = tokens.reshape(-1, 7, 2, 7, 2, 384)
        return grid.permute(0, 1, 3, 2, 4, 5).reshape(-1, 49, 1536)

    def forward(self, tokens):
        return self.out(F.gelu(self.merge(self.patches(tokens))))


class Student(nn.Module):
    def __init__(self, vision: VisionEncoder, language: Decoder):
        super().__init__()
        self.vision = vision
        self.language = language
        self.connector = Connector()

    def set_stage(self, stage):
        if stage not in ("alignment", "joint", "sft", "extra_sft", "lora"):
            raise ValueError(f"unknown training stage {stage}")
        self.requires_grad_(stage != "lora")
        self.train()
        if stage == "alignment":
            self.vision.requires_grad_(False).eval()
            self.language.requires_grad_(False).eval()
        elif stage == "lora":
            self.vision.eval()
            self.connector.eval()
            for layer in self.language.modules():
                if isinstance(layer, LoRALinear):
                    layer.lora_a.requires_grad_(True)
                    layer.lora_b.requires_grad_(True)
        # Gradients through frozen language operations train the Connector.

    def forward(self, image, before, after, routing_stats=False):
        visual = self.connector(self.vision(image))
        embedding = self.language.embedding
        return self.language(torch.cat((embedding(before), visual, embedding(after)), dim=1), routing_stats=routing_stats)
