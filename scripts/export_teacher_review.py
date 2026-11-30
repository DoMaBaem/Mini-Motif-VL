"""Export a self-contained HTML packet for reviewing pending Teacher responses offline."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from review_teacher import ROOT, load_image, next_round, read_previews, saved_decisions


def browser_image(root, row):
    rgb = load_image(root, row)
    # Keep the source image at full resolution so reviewers can inspect small details.
    path = root / row["image"]
    with Image.open(path) as source:
        mime = Image.MIME.get(source.format)
    if mime in {"image/jpeg", "image/png", "image/webp"}:
        data = path.read_bytes()
    else:
        dest = io.BytesIO()
        rgb.save(dest, format="PNG")
        mime, data = "image/png", dest.getvalue()
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data-cache/multimodal")
    cli.add_argument("--teacher", type=Path, default=ROOT / "runs/vlm-series-20261128/teacher")
    cli.add_argument("--folder", type=Path, help="Specific initial or replacement round")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    round_dir = args.folder or args.teacher
    override = os.environ.get("TEACHER_REVIEWS")
    found = next_round(args.teacher, round_dir, Path(override) if override else None)
    if not found:
        cli.exit(message="검수할 문항이 없습니다.\n")
    decisions, rows, keys = found
    saved = saved_decisions(decisions, keys)
    previews = read_previews(round_dir / "ai-previews.jsonl", keys)
    items = []
    for row in rows:
        key = row["review_key"]
        if key in saved or key not in previews:
            continue
        item = {field: row[field] for field in ("review_key", "prompt", "answer", "teacher_answer")}
        item["recommendation"], item["reason"] = previews[key]
        item["image"] = browser_image(args.data, row)
        items.append(item)
    if not items:
        cli.exit(message="AI 의견이 준비된 미검수 문항이 없습니다.\n")
    batch = hashlib.sha256(json.dumps([r["review_key"] for r in items]).encode()).hexdigest()
    payload = json.dumps(dict(batch=batch, items=items), ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("teacher_review.html").read_text()
    if template.count("__REVIEW_DATA__") != 1:
        raise ValueError("expected a single review data placeholder")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(template.replace("__REVIEW_DATA__", payload))
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, args.output)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"{len(items)}문항 · {args.output}")


if __name__ == "__main__":
    main()
