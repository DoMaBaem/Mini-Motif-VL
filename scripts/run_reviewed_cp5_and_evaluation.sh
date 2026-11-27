#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
py=.venv-tools/vlm-python/bin/python
data=${MM:-data-cache/multimodal}
work=${VLM_RUNS:-runs/vlm-series-20261128}
teacher="$work/teacher"
export PATH="$PWD/.venv-tools/git-package/usr/bin:$PATH" OMP_NUM_THREADS=2
mkdir -p "$work"
exec 9>"$work/final.lock"
flock -n 9 || exit 1
if [[ ! -s "$data/paired.jsonl" ]]; then
    args=(--root "$data" --source "$data/teacher_candidates.jsonl" --cache "$teacher/responses.sqlite")
    if [[ -s "$teacher/review-requests.jsonl" ]]; then
        reviews=${TEACHER_REVIEWS:-"$teacher/review-decisions.jsonl"}
        [[ -s "$reviews" ]] || { echo "Awaiting human decisions at $reviews"; exit 1; }
        args+=(--reviews "$reviews")
    fi
    bash scripts/run_logged.sh teacher-finalize "$py" -m data.teacher finalize "${args[@]}" --output "$data/paired.jsonl"
fi
"$py" scripts/run_vlm_series.py --phase cp5 --data "$data" --runs "$work"
bash scripts/run_logged.sh final-evaluation "$py" scripts/run_final_evaluation.py --data "$data"
