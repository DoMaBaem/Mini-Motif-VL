#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
py=.venv-tools/vlm-python/bin/python
data=${MM:-data-cache/multimodal}
work=${VLM_RUNS:-runs/vlm-series-20261128}
teacher="$work/teacher"
mkdir -p "$teacher"
exec 9>"$work/pipeline.lock"
flock -n 9 || exit 1
export PATH="$PWD/.venv-tools/git-package/usr/bin:$PATH" OMP_NUM_THREADS=2
if [[ ! -f "$data/teacher-reserve/summary.json" ]]; then
    bash scripts/run_logged.sh teacher-reserve "$py" -m data.teacher_reserve --root "$data"
fi
if [[ ! -f "$data/input-verification.json" ]]; then
    audit_dir=$(mktemp -d "$data/.verify-XXXXXXXX")
    trap 'rm -d -- "$audit_dir" 2>/dev/null || true' EXIT
    bash scripts/run_logged.sh multimodal-input-check "$py" scripts/verify_multimodal_inputs.py \
        --data "$data" --output "$audit_dir/input-verification.json"
    mv "$audit_dir/input-verification.json" "$data/input-verification.json"
fi
"$py" scripts/run_vlm_series.py --phase alignment-sft --data "$data" --runs "$work"
args=(--root "$data" --source "$data/teacher_candidates.jsonl" --cache "$teacher/responses.sqlite")
bash scripts/run_logged.sh teacher-responses "$py" -m data.teacher generate "${args[@]}"
if [[ ! -e "$teacher/review-requests.jsonl" ]]; then
    bash scripts/run_logged.sh teacher-export "$py" -m data.teacher export-review "${args[@]}" --output "$teacher/review-requests.jsonl"
fi
echo "Teacher responses and review requests: $teacher"
