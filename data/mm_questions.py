"""Question identity and answer review rules for the pinned multimodal sources."""
import re
import unicodedata

PROTOCOL = "canonical-questions-observed-train-v1"
MODES = ("freeform", "ocr", "count", "choice")


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


# Fixed response-style lines present in the pinned Cauldron vqav2/textvqa/docvqa shards.
CAULDRON_SUFFIXES = frozenset(normalized(line) for line in (
    "Provide a succinct answer.", "Make the answer very short.", "Give a very brief answer.",
    "Your response must be concise.", "Ensure brevity in your answer.", "Keep it short and to the point.",
    "Your answer should be very brief.", "Your answer should be compact.", "Provide a short and direct response.",
    "Offer a very short reply.", "Offer a terse response.", "Concise answer only.", "Answer briefly.",
    "Write a very short answer.", "Quick response, please.", "Short answer required.", "Be succinct.",
    "Keep it brief.",
))


def question_body(prompt):
    lines = prompt.rstrip().splitlines()
    if len(lines) > 1 and normalized(lines[-1]) in CAULDRON_SUFFIXES:
        return "\n".join(lines[:-1]).strip()
    return prompt.strip()


def canonical_question(prompt):
    return normalized(question_body(prompt))


def review_mode(task, prompt, answer):
    if task in ("textvqa", "docvqa"):
        return "ocr"
    q = canonical_question(prompt)
    if len(_OPTION.findall(q)) >= 2:
        return "choice"
    if re.search(r"\bhow many\b|\b(?:count|number of) (?:the |all )?\w+|몇\s*(?:개|명|대|마리|가지|장|사람|번|줄|팀|층|살|인|권|병|그루|송이|척|켤레)|몇이|몇입|몇인가|몇일|몇이나|몇으로", q):
        return "count"
    if ((" or " in q and len(normalized(answer).split()) <= 5)
            or re.search(r"\b(?:which of the following|choose one)\b|(?:중에서|중 어느|중 어떤|중 하나|중 무엇)|(?:인가요|입니까|인가|일까요)[,?].*(?:인가요|입니까|인가|일까요)|(?:[a-d][.)]|\([a-d]\))\s.*(?:[b-d][.)]|\([b-d]\))", q)
            or normalized(answer).strip(" .!?") in {"yes","no","네","예","아니요","아니오"}):
        return "choice"
    return "freeform"


def normalized_answer(text, mode):
    value = normalized(text)
    # Cauldron adds sentence punctuation even to single numbers and OCR answers.
    # Strip a terminal sentence period only, preserving numeric signs, decimals,
    # separators, units, accents, and interior punctuation.
    value = value.removesuffix(".").strip()
    if mode == "count":
        korean = re.fullmatch(r"(하나|한|둘|두|셋|세|넷|네|다섯|여섯|일곱|여덟|아홉|열|[0-9]+)\s*(개|명|마리|대|장|가지|권|팀|척|송이|그루|번|층|켤레)?", value)
        if korean:
            words = {"하나":1,"한":1,"둘":2,"두":2,"셋":3,"세":3,"넷":4,"네":4,
                     "다섯":5,"여섯":6,"일곱":7,"여덟":8,"아홉":9,"열":10}
            return str(words.get(korean[1],korean[1])) + (korean[2] or "")

        for number, en in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven",
                                     "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
                                     "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")):
            if value == en:
                return str(number)
    return value


_OPTION = re.compile(
    r"(?:^|\s)(?:\(([a-h1-8])\)|\[([a-h1-8])\]|([a-h1-8])[.):])\s+",
    re.IGNORECASE,
)
_ANSWER_ID = re.compile(r"(?:option\s+|choice\s+|선택지\s*)?[\[(]?([a-h1-8])[\])번]?", re.I)


def _ordinal(answer):
    match = _ANSWER_ID.fullmatch(answer)
    if not match:
        return None
    token = match[1].lower()
    return int(token) - 1 if token.isdecimal() else ord(token) - ord("a")


def _unique(matches):
    return next(iter(matches)) if len(matches) == 1 else None


def choice_id(prompt, answer):
    """Resolve a short answer against this question's options, rejecting ambiguous IDs."""
    body = canonical_question(prompt)
    answer = normalized_answer(answer, "choice")
    if not answer:
        return None
    markers = list(_OPTION.finditer(body))
    index = _ordinal(answer)
    if len(markers) >= 2:
        labels = [next(t for t in m.groups() if t) for m in markers]
        # Treat only conventional, sequential labels as interchangeable A/1, B/2 …
        if labels not in ([chr(ord("a")+i) for i in range(len(labels))],
                          [str(i+1) for i in range(len(labels))]):
            return None
        options = [normalized_answer(body[m.end():markers[i+1].start() if i+1<len(markers) else None], "choice")
                   for i,m in enumerate(markers)]
        if not all(options) or len(set(options)) != len(options):
            return None
        matches = {i for i, value in enumerate(options) if value == answer}
        if index is not None and index < len(options):
            matches.add(index)
        return _unique(matches)
    if markers:
        return None
    parts = re.split(r"\bor\b|\s(?:또는|아니면|혹은)\s", body)
    if len(parts) == 2:
        left = parts[0].strip(" ,:;?!")
        right = parts[1].strip(" ,:;?!")
        if not left or not right or re.search(r"(?<!\w)" + re.escape(right) + r"$", left):
            return None
        # Free prose before/after alternatives stays in the question. A verbal
        # answer must occupy a boundary of an alternative, allowing a shared noun.
        match = re.escape(answer)
        matches = set()
        if re.search(r"(?<!\w)"+match+r"$",left):
            matches.add(0)
        if re.match(r"^(?:(?:a|an|the) )?"+match+r"(?!\w)",right):
            matches.add(1)
        if index in (0,1):
            matches.add(index)
        return _unique(matches)
    if len(parts) != 1:
        return None
    binary = {"yes":"yes","no":"no","예":"yes","네":"yes","아니요":"no","아니오":"no"}
    return binary.get(answer)


def same_answer(mode, prompt, expected, actual):
    if mode == "choice":
        target = choice_id(prompt, expected)
        return target is not None and choice_id(prompt, actual) == target
    target = normalized_answer(expected, mode)
    return bool(target) and target == normalized_answer(actual, mode)


def identity_lines(root, reserve_manifest):
    """Reproducible, inspectable question identity for every non-caption manifest row."""
    import hashlib
    import json
    stages = ("val", "test", "joint", "sft", "teacher_candidates", "teacher_reserve")
    for stage in stages:
        path = reserve_manifest if stage == "teacher_reserve" else root / (stage + ".jsonl")
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["task"].endswith("_caption"):
                    continue
                prompt = row["prompt"]
                item = dict(stage=stage,id=row["id"],image_group=row["image_group"],
                            original_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                            question_body=question_body(prompt),canonical_question=canonical_question(prompt))
                yield json.dumps(item,ensure_ascii=False,sort_keys=True) + "\n"
