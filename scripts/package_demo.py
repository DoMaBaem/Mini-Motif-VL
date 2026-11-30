"""Export the VAL-selected final Student and exact tokenizer for offline inference."""
import argparse
import json
import math
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_model
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data.language import file_hash
from demo.generate import BUNDLE_FORMAT, DEMO_STAGES, build_student, bundle_metadata, verify_bundle
from models.decoder import DecoderConfig
from training.candidates import from_checkpoint
from training.config import VISION_VARIANTS


def read(path):
    return json.loads(path.read_text())


def write(path, contents):
    path.write_text(json.dumps(contents,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+"\n",encoding="utf8")


def chosen_student(results, tokenizer):
    vlm, final, report = results/"vlm-20261128", results/"final-evaluation", results/"final-report"
    selected = read(vlm/"demo-selection.json")
    selection = read(final/"selection.json")
    evidence = read(report/"provenance.json")
    demo = read(final/"demo.json")
    if (evidence["selection"] != selection or selection["demo"] != selected or demo["selection"] != selected
            or read(report/"demo.json") != demo or file_hash(report/"demo.json") != evidence["outputs"]["demo.json"]
            or set(demo["examples"]) != {"ko_caption","en_caption","ko_vqa","en_vqa","textvqa","docvqa"}):
        raise ValueError("incomplete final demo or mixed evaluation selection")
    tok_sha = file_hash(tokenizer)
    if tok_sha != selection["tokenizer"]:
        raise ValueError("tokenizer mismatch with selected final evaluation")
    variant = read(vlm/"alignment-selection.json")["variant"]
    stages = set(selection["vlm"])
    if stages not in (set(DEMO_STAGES), {"joint","sft","extra_sft","kd"}):
        raise ValueError("incomplete or mixed final evaluation stage set")
    records = {s:read(vlm/f"{s}-{variant}.json") for s in stages}
    if any(r["stage"] != s or r["variant"] != variant or r["tokenizer"] != tok_sha or
           r["checkpoint_sha256"] != selection["vlm"][s] or not math.isfinite(r["final_val_ce"])
           for s,r in records.items()):
        raise ValueError("final evaluation contains a different stage, tokenizer or checkpoint")
    stage = selected["stage"]
    r = records[stage]
    if (selected["sha256"] != r["checkpoint_sha256"] or selected["checkpoint"] != r["checkpoint"]
            or selected["val_ce"] != r["final_val_ce"]
            or any(r["final_val_ce"] >= other["final_val_ce"] for s,other in records.items() if s != stage)):
        raise ValueError("checkpoint is not the unique terminal VAL winner")
    cp = Path(r["checkpoint"])
    run = Path(r["run"])
    terminal = read(run/"summary.json")
    if (cp.resolve() != (run/terminal["checkpoint"]).resolve() or terminal["steps"] != r["steps"] or
            terminal["target_tokens"] != r["target_tokens"] or terminal.get("checkpoint_sha256",selected["sha256"]) != selected["sha256"]
            or file_hash(cp) != selected["sha256"]):
        raise ValueError("terminal training checkpoint or digest mismatch")
    source = dict(stage=stage,variant=variant,checkpoint_sha256=selected["sha256"],tokenizer_sha256=tok_sha,
                  training_commit=r["code"],val_ce=r["final_val_ce"],selection_metric=selected["metric"],
                  steps=r["steps"],target_tokens=r["target_tokens"],train_manifest_sha256=r["train_manifest"],
                  val_manifest_sha256=r["val_manifest"],parents=r["parent"],benchmark_ids_sha256=selection["benchmark_ids"],
                  common_language_sha256=selection["lm"],report_sha256=file_hash(report/"provenance.json"))
    return source,cp


def package(results, tokenizer, output):
    source,cp = chosen_student(results,tokenizer)

    def check_existing():
        manifest,_ = verify_bundle(output)
        if manifest["source"] != source:
            raise ValueError("existing demo bundle belongs to a different selection")
        return manifest

    if output.exists():
        return check_existing()
    # Training checkpoints are created locally and checked against selection before use.
    # Restricted loading suffices for the plain tensors and metadata in a native Student checkpoint.
    saved = torch.load(cp,map_location="cpu",mmap=True,weights_only=True)
    if (saved["complete"] is not True or (saved["stage"],saved["variant"],saved["tokenizer"],saved["step"],saved["targets"])
            != (source["stage"],source["variant"],source["tokenizer_sha256"],source["steps"],source["target_tokens"])
            or saved["step"] <= 0 or saved["targets"] <= 0 or saved["info"]["parent"] != source["parents"]
            or saved["info"]["train"] != source["train_manifest_sha256"] or saved["info"]["val"] != source["val_manifest_sha256"]):
        raise ValueError("incomplete or mixed training checkpoint")
    vocab = Tokenizer.from_file(str(tokenizer))
    if vocab.get_vocab_size() != DecoderConfig().vocab or any(vocab.token_to_id("<"+k+">") is None
                                                               for k in ("BOS","IMAGE","USER","ASSISTANT","EOS")):
        raise ValueError("tokenizer vocabulary differs from the Student")
    vision = from_checkpoint(saved["vision_config"]) if "vision_config" in saved else VISION_VARIANTS[saved["variant"]]
    student = build_student(vision,saved["post_multiplier"])
    state = saved["model"]
    student.load_state_dict(state,strict=True)
    # Detect dtype conversions or contradictory duplicate tied parameters before deduplicating storage.
    for key,tensor in student.state_dict().items():
        if tensor.dtype != state[key].dtype or not torch.equal(tensor,state[key]):
            raise ValueError(f"checkpoint contains incompatible or conflicting tied weights: {key}")
    config = dict(format=BUNDLE_FORMAT,stage=source["stage"],variant=source["variant"],
                  checkpoint_sha256=source["checkpoint_sha256"],tokenizer_sha256=source["tokenizer_sha256"],
                  vision_config=asdict(vision),post_multiplier=saved["post_multiplier"],decoder_config=asdict(DecoderConfig()),
                  output_projection="language.embedding.weight")
    del saved,state
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp)/"student-demo"
        staging.mkdir()
        write(staging/"config.json",config)
        shutil.copyfile(tokenizer,staging/"tokenizer.json")
        config_hash = file_hash(staging/"config.json")
        save_model(student,str(staging/"model.safetensors"),metadata=bundle_metadata(config,config_hash))
        files = {name:file_hash(staging/name) for name in ("model.safetensors","config.json","tokenizer.json")}
        manifest = dict(format=BUNDLE_FORMAT,files=files,source=source)
        write(staging/"manifest.json",manifest)
        verify_bundle(staging)
        try:
            staging.rename(output)
        except OSError:
            if output.is_dir():
                return check_existing()
            raise
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--tokenizer",type=Path,default=Path("data-cache/tokenizers-200m/super32/tokenizer.json"))
    parser.add_argument("--output","--bundle",type=Path,default=Path("runs/vlm-series-20261128/submission/student-demo"))
    args = parser.parse_args()
    item = package(args.results,args.tokenizer,args.output)
    print(json.dumps(dict(bundle=str(args.output),stage=item["source"]["stage"],files=item["files"],
                          manifest_sha256=file_hash(args.output/"manifest.json")),indent=2))
