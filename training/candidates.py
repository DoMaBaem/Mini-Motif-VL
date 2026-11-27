"""Construct validation-selected Vision combinations from fixed single-axis alternatives."""
from dataclasses import replace

from training.config import VISION_VARIANTS, VisionConfig

COMBINATIONS = ("c1", "c2", "c3", "c4", "gstar")


def candidates(attention, ffn, residual, global_source=None):
    if attention not in ("b0","a1") or ffn not in ("b0","f1","f2") or residual not in ("b0","r1","r2"):
        raise ValueError("each winning axis must come from its matched comparison")
    baseline = VisionConfig()
    a,f,r = (VISION_VARIANTS[k] for k in (attention, ffn, residual))
    variants = dict(VISION_VARIANTS)
    for name, axes in (("c1","af"),("c2","ar"),("c3","fr"),("c4","afr")):
        ff = f if "f" in axes else baseline
        variants[name] = replace(baseline, attention=a.attention if "a" in axes else baseline.attention,
                                 ffn=ff.ffn, ffn_hidden=ff.ffn_hidden,
                                 residual=r.residual if "r" in axes else baseline.residual)
    if global_source is not None:
        if global_source not in variants or global_source == "g0":
            raise ValueError("G* requires a completed hybrid candidate")
        variants["gstar"] = replace(variants[global_source], attention_pattern=("global",)*8)
    return variants


def resolve(name, selection):
    if name in VISION_VARIANTS:
        return VISION_VARIANTS[name]
    variants = candidates(selection["attention"], selection["ffn"], selection["residual"],
                          selection.get("global_source"))
    config = variants[name]
    first = next(k for k,v in variants.items() if v == config)
    if first != name:
        raise ValueError(f"{name} duplicates {first}; reuse its completed run")
    return config


def validate_architecture(config):
    allowed = set()
    for attention in ("b0","a1"):
        for ffn in ("b0","f1","f2"):
            for residual in ("b0","r1","r2"):
                selected = candidates(attention, ffn, residual,"c4")
                allowed.update(selected.values())
    if config not in allowed:
        raise ValueError("unsupported vision checkpoint configuration")
    return config

def from_checkpoint(value):
    return validate_architecture(VisionConfig(**{**value, "attention_pattern": tuple(value["attention_pattern"])}))
