"""Score CSAT answer-only predictions, or generate them using the Mini-Motif student."""

import argparse
import json
import math
import re
import tempfile
import unicodedata
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path


SUBJECTS = ("kor", "math", "eng")
FAILURES = ("context_overflow", "inference_error")


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize(text, kind):
    """Match only one complete choice or a 0–999 short answer."""
    if kind not in ("mcq", "integer"):
        raise ValueError(f"Unknown answer type: {kind}")
    if isinstance(text, bool) or not isinstance(text, (str, int)):
        return None
    value = unicodedata.normalize("NFKC", str(text)).strip()
    value = re.sub(r"^(?:정답|답)\s*(?:은|는)?\s*[:：]?\s*", "", value)
    if kind == "mcq":
        match = re.fullmatch(r"([1-5])\s*(?:번)?[.]?", value)
        return match[1] if match else None
    return str(int(value)) if re.fullmatch(r"[0-9]{1,3}", value) else None


def _metrics(rows):
    count = len(rows)
    correct = sum(row["correct"] for row in rows)
    valid = sum(row["valid"] for row in rows)
    earned = sum(row["points"] for row in rows if row["correct"])
    possible = sum(row["points"] for row in rows)
    return {
        "n": count, "correct": correct, "accuracy_pct": 100 * correct / count,
        "earned_points": earned, "possible_points": possible, "score_pct": 100 * earned / possible,
        "valid_answers": valid, "valid_answer_rate_pct": 100 * valid / count,
        "missing": sum(row["missing"] for row in rows),
        "invalid_format": sum(row["status"] == "invalid_format" for row in rows),
        "context_overflow": sum(row["status"] == "context_overflow" for row in rows),
        "inference_error": sum(row["status"] == "inference_error" for row in rows),
    }


def score(gold, predictions):
    """Missing, malformed and failed predictions stay in all denominators."""
    gold = list(gold)
    ids = {row["id"] for row in gold}
    if not gold or len(ids) != len(gold):
        raise ValueError("Gold split must be nonempty and have unique IDs")
    guesses = {}
    for row in predictions:
        key = row["id"]
        if key not in ids or key in guesses:
            raise ValueError(f"Unknown or repeated prediction ID: {key}")
        if row.get("status", "ok") not in ("ok", *FAILURES):
            raise ValueError(f"Unsupported prediction status for {key}: {row['status']}")
        if "prediction" not in row:
            raise ValueError(f"Missing prediction field for {key}")
        guesses[key] = row

    groups = defaultdict(list)
    details = []
    for row in gold:
        key, subject, kind = row["id"], row["subject"], row["answer_type"]
        if subject not in SUBJECTS or kind not in ("mcq", "integer"):
            raise ValueError(f"Invalid subject or answer type for {key}")
        answers = row["accepted_answers"]
        if (not isinstance(answers, list) or not answers
                or any(not isinstance(a, str) or normalize(a, kind) != a for a in answers)):
            raise ValueError(f"Expected canonical accepted answers for {key}")
        if type(row["points"]) is not int or row["points"] < 1:
            raise ValueError(f"Expected positive integer points for {key}")
        guess = guesses.get(key, {})
        missing = key not in guesses
        status = "missing" if missing else guess.get("status", "ok")
        raw = guess.get("prediction")
        value = normalize(raw, kind) if status == "ok" else None
        if status == "ok" and value is None:
            status = "invalid_format"
        detail = {
            "id": key, "subject": subject, "answer_type": kind, "prediction": raw,
            "accepted_answers": answers, "normalized": value, "valid": value is not None,
            "correct": value in answers, "points": row["points"], "missing": missing,
            "status": status,
        }
        if "error" in guess:
            detail["error"] = guess["error"]
        details.append(detail)
        groups[subject].append(detail)
        if subject == "math":
            groups["math_" + kind].append(detail)

    by_group = {name: _metrics(rows) for name, rows in groups.items()}
    macro = None
    if all(s in by_group for s in SUBJECTS):
        macro = sum(by_group[s]["accuracy_pct"] for s in SUBJECTS) / len(SUBJECTS)
    return {"subject_macro_accuracy_pct": macro, "overall": _metrics(details), "groups": by_group}, details


def _generate(model, dataset, index, device, limit):
    import torch
    from data.csat import ContextOverflow

    pixels, before, prompt = dataset.batch(index, device, include_gold=False)
    decoder = model.language
    visual = model.connector(model.vision(pixels))
    sequence = torch.cat((decoder.embedding(before), visual, decoder.embedding(prompt)), dim=1)
    generated = []
    for step in range(limit):
        if sequence.shape[1] > decoder.config.context:
            raise ContextOverflow("Generated sequence exceeds decoder context")
        logits = decoder(sequence)[0][:, -1, :]
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite next-token logits")
        choice = logits.argmax(dim=-1)
        token = choice.item()
        if token == dataset.special["EOS"]:
            break
        generated.append(token)
        if step + 1 < limit:
            sequence = torch.cat((sequence, decoder.embedding(choice[:, None])), dim=1)
    return dataset.tokenizer.decode(generated, skip_special_tokens=False)


def _answer_loss(model, dataset, index, device):
    from training.targets import target_loss

    pixels, before, after, labels = dataset.batch(index, device, include_gold=True)
    total, count = target_loss(model(pixels, before, after)[0], labels)
    loss = total.item()
    if not math.isfinite(loss):
        raise FloatingPointError("Non-finite answer-token cross entropy")
    return loss, int(count.item())


def evaluate_model(model, dataset, device, *, max_new_tokens=8, compute_ce=True):
    """Return summary, raw predictions and scored items. CE is per answer token including EOS."""
    import torch
    from data.csat import ContextOverflow

    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 8:
        raise ValueError("max_new_tokens must be between 1 and 8")
    modes = [(module, module.training) for module in model.modules()]
    predictions, ce_errors = [], {}
    loss_sum, tokens = 0.0, 0
    device = torch.device(device)
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    try:
        model.eval()
        with torch.inference_mode(), amp:
            for index, row in enumerate(dataset.rows):
                key = row["id"]
                try:
                    answer = _generate(model, dataset, index, device, max_new_tokens)
                    prediction = {"id": key, "prediction": answer, "status": "ok"}
                except (ContextOverflow, FloatingPointError, RuntimeError) as exc:
                    status = "context_overflow" if isinstance(exc, ContextOverflow) else "inference_error"
                    prediction = {"id": key, "prediction": None, "status": status, "error": str(exc)}
                predictions.append(prediction)
                if compute_ce:
                    try:
                        item_loss, item_tokens = _answer_loss(model, dataset, index, device)
                        loss_sum += item_loss
                        tokens += item_tokens
                    except (ContextOverflow, FloatingPointError, RuntimeError) as exc:
                        ce_errors[key] = f"{type(exc).__name__}: {exc}"
    finally:
        # set_stage("lora") freezes selected submodules in eval mode even while training.
        for module, training in modes:
            module.training = training

    summary, detail = score(dataset.rows, predictions)
    summary.update(target_ce=loss_sum / tokens if tokens and not ce_errors else None,
                   target_tokens=tokens, ce_error_count=len(ce_errors))
    for item in detail:
        if item["id"] in ce_errors:
            item["ce_error"] = ce_errors[item["id"]]
    return summary, predictions, detail


def main():
    parser = argparse.ArgumentParser(description="Score external or student predictions on a released CSAT split")
    parser.add_argument("--gold", required=True, type=Path, help="dataset/val.jsonl or dataset/test.jsonl")
    parser.add_argument("--predictions", required=True, type=Path, help="JSONL records with id and prediction")
    parser.add_argument("--output", required=True, type=Path, help="New results directory")
    args = parser.parse_args()
    summary, details = score(read_rows(args.gold), read_rows(args.predictions))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("Output directory already exists")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        stage = Path(work) / "results"
        stage.mkdir()
        (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        with (stage / "items.jsonl").open("w", encoding="utf8") as stream:
            for item in details:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
