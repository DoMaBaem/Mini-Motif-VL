"""Pinned static answer extraction, consensus and ANLS scoring for the external VQA holdouts."""
import hashlib
import sys
from pathlib import Path

import requests

REVISION = "757f01500c77fd9043611bcea6ad8b012579426b"
REFERENCE = {
    "lmms_eval/api/chat_response.py": "1546938efef3b122b707aa73a7d93e473d03d041",
    "lmms_eval/tasks/_task_utils/mcq_extract.py": "4298fb317091326cbd1dd9652a73016956f4bb75",
    "lmms_eval/tasks/_task_utils/vqa_eval_metric.py": "1905e32697ac35963ff2767589e77ac594a0095a",
    "lmms_eval/tasks/mmbench/mmbench_evals.py": "f0681f6c75063b61effc92662a5461125807261c",
}


def dependencies(root):
    root = (root / REVISION).resolve()
    for name, expected in REFERENCE.items():
        local = root / name
        if local.exists():
            payload = local.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/EvolvingLMMs-Lab/lmms-eval/{REVISION}/{name}"
            res = requests.get(url, timeout=30)
            res.raise_for_status()
            payload = res.content
        header = b"blob " + str(len(payload)).encode() + b"\0"
        if hashlib.sha1(header + payload).hexdigest() != expected:
            raise ValueError(f"reference scorer integrity check failed for {name}")
        if not local.exists():
            local.parent.mkdir(parents=True,exist_ok=True)
            local.write_bytes(payload)
    sys.path.insert(0, str(root))
    from lmms_eval.tasks._task_utils import mcq_extract, vqa_eval_metric
    from lmms_eval.tasks.mmbench import mmbench_evals
    for module in (mcq_extract, vqa_eval_metric, mmbench_evals):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError("loaded a different lmms-eval installation")
    return vqa_eval_metric.EvalAIAnswerProcessor(), mmbench_evals.MMBench_Evaluator(), mcq_extract.extract_mcq_answer


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = new
    return row[-1]


def anls(pred, answers):
    norm = lambda text: " ".join(text.strip().lower().split())
    if not answers:
        raise ValueError("missing DocVQA references")
    distances = []
    for answer in answers:
        length = max(len(answer.upper()), len(pred.upper()))
        distances.append(edit_distance(norm(answer), norm(pred)) / length if length else 0)
    score = 1 - min(distances)
    return score if score >= 0.5 else 0.0


def consensus(pred, answers, normalize):
    if len(answers) != 10:
        raise ValueError("TextVQA requires ten annotator answers")
    matches = [normalize(ans) == normalize(pred) for ans in answers]
    count = sum(matches)
    return sum(min(1.0, (count - int(match)) / 3) for match in matches) / 10


def extract(pred, choices, evaluator, robust_extract):
    record = {**dict.fromkeys("ABCD"), **choices, "prediction": pred.strip()}
    option = evaluator.prefetch_answer(record)
    if not option:
        option = robust_extract(pred, choices=sorted(evaluator.build_choices(record)))
    return option


def prompt(row):
    if row["task"] != "K-MMBench":
        return row["question"] + "\nAnswer the question using a single word or phrase.", 64
    # NCSOFT's Korean inference template. The caller supplies the original image.
    lines = []
    if row["hint"] and row["hint"] != "nan":
        lines.append("힌트: " + row["hint"])
    lines += ["질문: " + row["question"], "Options:"]
    for key, value in sorted(row["options"].items()):
        if value and value != "nan":
            lines.append(f"{key}. {value}")
    lines += ["", "주어진 선택지 중 해당 옵션의 문자로 바로 답하세요."]
    return "\n".join(lines), 8
