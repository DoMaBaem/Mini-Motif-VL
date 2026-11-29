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
    bash scripts/run_logged.sh teacher-finalize "$py" scripts/replenish_teacher.py \
        --root "$data" --work "$teacher" --reviews "${TEACHER_REVIEWS:-$teacher/review-decisions.jsonl}"
fi
"$py" scripts/run_vlm_series.py --phase cp5 --data "$data" --runs "$work"
bash scripts/run_logged.sh final-evaluation "$py" scripts/run_final_evaluation.py --data "$data"
bash scripts/run_logged.sh final-report "$py" -m analysis.final_report --data "$data" --teacher "$teacher"
bundle="$work/submission/student-demo"
bash scripts/run_logged.sh submission-model "$py" scripts/package_demo.py --output "$bundle"
bash scripts/run_logged.sh submission-source-and-card python3 scripts/prepare_submission.py --revision refs/remotes/origin/main --bundle "$bundle"
presentation_py=${PRESENTATION_PYTHON:-.venv-tools/submission-python/bin/python}
bash scripts/run_logged.sh submission-slides "$presentation_py" scripts/build_presentation.py --mode final --data "$data"
bash scripts/run_logged.sh submission-video nice -n 10 "$presentation_py" scripts/build_presentation_video.py --mode final
