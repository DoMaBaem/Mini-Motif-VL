"""Probe existing C4 checkpoints with paired CSAT crops and balanced visual controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

from PIL import Image, ImageDraw, ImageFont
import torch
import yaml

from data.language import file_hash
from data.multimodal import pixels
from evaluation.artifacts import atomic_json
from evaluation.csat_choice_diagnostic import image_permutation
from training.exam_sft import DEFAULT_CONFIG, load_model, open_split, restore_adapter


def digit_ids(tokenizer):
    ids = [tokenizer.encode(str(i)).ids for i in range(1, 6)]
    if any(len(x) != 1 for x in ids) or len(set(x[0] for x in ids)) != 5:
        raise ValueError("Expected five distinct single-token answers")
    return [x[0] for x in ids]


def predict(model, image, before, after, digits):
    device = digits.device
    logits = model(pixels(image).unsqueeze(0).to(device),
                   torch.tensor([before], device=device), torch.tensor([after], device=device))[0]
    scores = logits[0, -1, digits].float()
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite digit logits")
    return str(1 + scores.argmax().item())


def score(rows, key):
    return dict(items=len(rows), correct=sum(r[key] in r["gold"] for r in rows),
                predictions=dict(Counter(r[key] for r in rows)))


def exam(model, dataset, digits):
    indices = [i for i, r in enumerate(dataset.rows)
               if r["answer_type"] == "mcq" and len(r["images"]) > 1
               and r["input_layout"] == "original_question_crop_mirror"
               and Path(r["asset_source"]["crop_sources"][-1]).name == f'q{r["question_number"]:02d}.png']
    partners = image_permutation(dataset.rows, indices)

    def last_part(i):
        # load_image verifies source bytes and handles transparency before stacking.
        image = dataset.load_image(i)
        w, h = dataset.rows[i]["image_sizes"][-1]
        return image.crop((0, image.height-h, w, image.height))

    rows = []
    for i in indices:
        r = dataset.rows[i]
        before, after, _ = dataset.parts(i, include_gold=False)
        predictions = {key: predict(model, img, before, after, digits) for key, img in (
            ("complete", dataset.load_image(i)), ("question", last_part(i)),
            ("wrong_question", last_part(partners[i])))}
        rows.append(dict(id=r["id"], partner=dataset.rows[partners[i]]["id"],
                         gold=r["accepted_answers"], **predictions))
    return rows


def visual_controls(model, dataset, digits, font_path):
    """Match nuisance variables across labels. Partner labels cycle within each block."""
    rng = random.Random(42)
    rows = []
    for task, prompt in (("ocr", "이미지에 적힌 숫자는 무엇인가요? 숫자만 답하세요."),
                         ("count", "이미지에 검은 원이 몇 개 있나요? 숫자만 답하세요.")):
        before = [dataset.special["BOS"], dataset.special["IMAGE"]]
        after = [dataset.special["USER"], *dataset.tokenizer.encode(prompt).ids, dataset.special["ASSISTANT"]]
        for block in range(20):
            font = ImageFont.truetype(str(font_path), rng.randint(83, 132))
            center = (112+rng.randint(-20, 20), 112+rng.randint(-20, 20))
            cells = [(x+rng.randint(-5, 5), y+rng.randint(-5, 5))
                     for x in (48, 112, 176) for y in (48, 112, 176)]
            rng.shuffle(cells)
            answers = []
            for number in range(1, 6):
                image = Image.new("RGB", (224, 224), "white")
                draw = ImageDraw.Draw(image)
                if task == "ocr":
                    draw.text(center, str(number), fill="black", font=font, anchor="mm")
                else:
                    for x, y in cells[:number]:
                        draw.ellipse((x-13, y-13, x+13, y+13), fill="black")
                answers.append(predict(model, image, before, after, digits))
            shift = 1 + block % 4
            for j in range(5):
                rows.append(dict(task=task, block=block, gold=[str(j+1)], original=answers[j],
                                 swapped=answers[(j+shift)%5], partner_gold=str(1+(j+shift)%5)))
    return rows


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    device = torch.device("cuda")
    model, tokenizer = load_model(args.base, args.tokenizer, config, device)
    dataset = open_split(args.data, "val", tokenizer, config["dataset"])
    digits = torch.tensor(digit_ids(tokenizer), device=device)
    selection = json.loads((args.run / "selection.json").read_text())
    adapter = args.run / "latest.pt"
    if file_hash(adapter) != selection["checkpoint_sha256"]:
        raise ValueError("Selected adapter checksum mismatch")
    state = torch.load(adapter, map_location="cpu", weights_only=False)
    if state["best_step"] != selection["selected_step"]:
        raise ValueError("Selected adapter step mismatch")
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  selected_step=state["best_step"], seed=42, visual_tokens=49, image_size=224,
                  val_sha256=dataset.digest, base_sha256=config["model"]["checkpoint_sha256"],
                  adapter_sha256=selection["checkpoint_sha256"], font_sha256=file_hash(args.font),
                  script_sha256=file_hash(Path(__file__)), checkpoints={})
    evidence = {}
    for stage in ("cp5", "cp6"):
        if stage == "cp6":
            restore_adapter(model, state["best_adapter"])
        model.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            controls = visual_controls(model, dataset, digits, args.font)
            exams = exam(model, dataset, digits)
        result = {task: {key: score([r for r in controls if r["task"] == task], key)
                         for key in ("original", "swapped")} for task in ("ocr", "count")}
        result["exam"] = {key: score(exams, key) for key in ("complete", "question", "wrong_question")}
        evidence[stage] = dict(exam=exams, controls=controls)
        report["checkpoints"][stage] = result
        print(stage, json.dumps(result), flush=True)
    torch.cuda.synchronize()
    report["elapsed_seconds"] = time.monotonic() - start
    atomic_json(args.rows, evidence)
    report["rows_sha256"] = file_hash(args.rows)
    atomic_json(args.output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "base", "tokenizer", "run", "rows", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--font", type=Path, default=Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    run(p.parse_args())
