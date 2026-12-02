"""Serve the CP-6 exam checkpoint locally on the verified validation questions."""
import argparse
import copy
from io import BytesIO
import json
from pathlib import Path
from threading import Lock

from flask import Flask, abort, render_template, request, send_file
import torch
import yaml

from data.language import file_hash
from evaluation.csat import _generate, normalize
from evaluation.csat_choice_diagnostic import image_permutation
from training.exam_sft import DEFAULT_CONFIG, load_model, open_split, restore_adapter


def create_app():
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    base = Path(json.loads(Path("results/vlm-20261128/extra_sft-c4.json").read_text())["checkpoint"])
    run = Path("runs/csat-c4-seed42")
    selected = json.loads((run / "selection.json").read_text())
    checkpoint = run / "latest.pt"
    if file_hash(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("CP-6 checkpoint checksum mismatch")
    device = torch.device("cuda")
    model, tok = load_model(base, Path("data-cache/tokenizers-200m/super32/tokenizer.json"), cfg, device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state["best_step"] != selected["selected_step"]:
        raise ValueError("Selected adapter step mismatch")
    restore_adapter(model, state["best_adapter"])
    model.eval()
    dataset = open_split(Path("data-cache/csat-2022-2026"), "val", tok, cfg["dataset"])
    partners = image_permutation(dataset.rows, [i for i, r in enumerate(dataset.rows) if r["answer_type"] == "mcq"])
    swapped = copy.copy(dataset)
    swapped.load_image = lambda i: dataset.load_image(partners[i])
    guard = Lock()
    app = Flask(__name__)

    @app.route("/", methods=["GET", "POST"])
    def home():
        i = request.args.get("item", 0, type=int)
        if not 0 <= i < len(dataset):
            abort(404)
        row = dataset.rows[i]
        result = None
        if request.method == "POST":
            mode = request.form.get("mode")
            if mode not in ("original", "swapped") or (mode == "swapped" and i not in partners):
                abort(400)
            view = swapped if mode == "swapped" else dataset
            with guard, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                raw = _generate(model, view, i, device, cfg["evaluation"]["max_new_tokens"])
            parsed = normalize(raw, row["answer_type"])
            status = "형식 오류" if parsed is None else ("정답" if parsed in row["accepted_answers"] else "오답")
            result = dict(raw=raw, status=status, mode=mode, gold=" / ".join(row["accepted_answers"]))
        shown = partners[i] if result and result["mode"] == "swapped" else i
        return render_template("exam.html", rows=dataset.rows, i=i, row=row, shown=shown,
                               can_swap=i in partners, result=result)

    @app.get("/image/<int:i>")
    def image(i):
        if i >= len(dataset):
            abort(404)
        buf = BytesIO()
        dataset.load_image(i).save(buf, format="PNG")
        buf.seek(0)
        return send_file(buf, mimetype="image/png")

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5056)
    create_app().run(host="127.0.0.1", port=parser.parse_args().port)
