"""Import an operator's browser JSONL into a CP-5 review round on the laptop."""
import argparse
import fcntl
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.mm_questions import MODES, same_answer
from data.teacher import read_rows
from scripts.review_teacher import review_keys, saved_decisions


def human_verdict(item, requests):
    if not isinstance(item, dict):
        raise ValueError("사람 검수 결과는 JSON 객체여야 합니다.")
    key = item.get("review_key")
    if not isinstance(key, str) or key not in requests:
        raise ValueError("이 회차의 검수 요청에 없는 review_key입니다.")
    reviewer = item.get("reviewer")
    mode = item.get("confirmed_mode")
    decision = item.get("decision")
    if (not isinstance(reviewer, str) or not reviewer.strip()
            or mode not in MODES or decision not in ("accepted", "rejected")):
        raise ValueError("검수자 이름, 확인한 질문 유형, 승인 또는 거절 판정이 필요합니다.")
    row = requests[key]
    if decision == "accepted" and mode != "freeform" and not same_answer(mode, row["prompt"], row["answer"], row["teacher_answer"]):
        raise ValueError(f"객관형 승인과 원천 정답이 일치하지 않습니다. {row['id']}")
    return dict(review_key=key, decision=decision, reviewer=reviewer.strip(), confirmed_mode=mode)


def import_reviews(download, folder, destination):
    requests = read_rows(folder / "review-requests.jsonl")
    expected = review_keys(requests)
    by_key = {r["review_key"]:r for r in requests}
    incoming = {}
    with download.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = human_verdict(json.loads(line), by_key)
                key = record["review_key"]
                if key in incoming and incoming[key] != record:
                    raise ValueError(f"같은 문항에 서로 다른 판정이 있습니다. {by_key[key]['id']}")
                incoming[key] = record
            except ValueError as exc:
                raise ValueError(f"{download.name} {number}행 · {exc}") from exc
    if not incoming:
        raise ValueError("가져올 사람 검수 결과가 없습니다.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_name(destination.name+".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("같은 회차를 검수 중입니다. 검수창을 닫거나 다른 가져오기가 끝난 뒤 다시 실행하세요.") from exc
        try:
            saved = saved_decisions(destination, expected)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"기존 검수 파일의 형식을 확인하세요. {destination}") from exc
        for key, previous in saved.items():
            verdict = human_verdict(previous, by_key)
            if key in incoming and incoming[key] != verdict:
                raise ValueError(f"기존 사람 검수 결과와 충돌합니다. {by_key[key]['id']}")
        added = [r for k,r in incoming.items() if k not in saved]
        if added:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=destination.parent, delete=False) as out:
                tmp = Path(out.name)
                try:
                    for record in (*saved.values(), *added):
                        out.write(json.dumps(record, ensure_ascii=False)+"\n")
                    out.flush()
                    os.fsync(out.fileno())
                    os.replace(tmp, destination)
                finally:
                    tmp.unlink(missing_ok=True)
    return dict(added=len(added), already_saved=len(incoming)-len(added),
                reviewed=len(saved)+len(added), total=len(expected), destination=str(destination))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("download", type=Path, help="브라우저에서 내려받은 사람 검수 JSONL")
    cli.add_argument("--teacher", type=Path, default=Path(os.environ.get("VLM_RUNS", ROOT/"runs/vlm-series-20261128"))/"teacher",
                     help="최초 Teacher 검수 디렉터리")
    cli.add_argument("--folder", type=Path, help="보충 회차 디렉터리 (예시 round-001의 전체 경로)")
    args = cli.parse_args()
    folder = args.folder or args.teacher
    destination = folder/"review-decisions.jsonl"
    if folder.resolve() == args.teacher.resolve() and os.environ.get("TEACHER_REVIEWS"):
        destination = Path(os.environ["TEACHER_REVIEWS"])
    try:
        r = import_reviews(args.download, folder, destination)
    except (OSError, ValueError, KeyError) as exc:
        cli.exit(1, f"가져오기를 완료하지 못했습니다. {exc}\n")
    print(f"새 결정 {r['added']}건 · 기존과 동일 {r['already_saved']}건 · 이 회차 검수 {r['reviewed']}/{r['total']}건\n{r['destination']}")


if __name__ == "__main__":
    main()
