"""Cross-check the analytical per-image totals against eager PyTorch dispatch."""
import json

import timm
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from analysis.vision_flops import count
from models.vision import VisionClassifier
from training.config import VISION_VARIANTS


def audit():
    reports = {}
    specs = dict(VISION_VARIANTS)
    specs["deit-s16"] = dict(name="deit_small_patch16_224", num_classes=100, pretrained=False)
    for name, spec in specs.items():
        if name == "deit-s16":
            model = timm.create_model(spec["name"], pretrained=False, num_classes=100)
        else:
            model = VisionClassifier(spec, 42, False)
        model.eval()
        with torch.inference_mode(), FlopCounterMode(display=False) as counter, sdpa_kernel(SDPBackend.MATH):
            model(torch.zeros((1, 3, 224, 224)))
        report = count(spec)
        measured = counter.get_total_flops()
        if measured != report["flops_per_image"]:
            raise ValueError(f"{name}: dispatcher counted {measured}, analytical total {report['flops_per_image']}")
        reports[name] = {**report, "eager_dispatch_flops": measured}
    return {"pytorch": str(torch.__version__), "timm": timm.__version__, "device": "cpu", "models": reports}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
