#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
py=.venv-tools/vlm-python/bin/python
data=${MM:-data-cache/multimodal}
work=${VLM_RUNS:-runs/vlm-series-20261128}
export PATH="$PWD/.venv-tools/git-package/usr/bin:$PATH" OMP_NUM_THREADS=2
mkdir -p "$work"
exec 9>"$work/final.lock"
flock 9  # A standalone full-SFT run may still be finishing under this same lock.
bash scripts/run_logged.sh cp5-source "$py" -m data.cp5_source --data "$data"
"$py" scripts/run_vlm_series.py --phase cp5 --data "$data" --runs "$work"
bash scripts/run_logged.sh final-evaluation "$py" scripts/run_final_evaluation.py --data "$data"
bash scripts/run_logged.sh final-report "$py" -m analysis.final_report --data "$data"
bundle="$work/submission/student-demo"
bash scripts/run_logged.sh submission-model "$py" scripts/package_demo.py --output "$bundle"
bash scripts/run_logged.sh submission-source-and-card python3 scripts/prepare_submission.py --revision refs/remotes/origin/main --bundle "$bundle"
presentation_py=${PRESENTATION_PYTHON:-.venv-tools/submission-python/bin/python}
bash scripts/run_logged.sh submission-slides "$presentation_py" scripts/build_presentation.py --mode final --data "$data"
bash scripts/run_logged.sh submission-video nice -n 10 "$presentation_py" scripts/build_presentation_video.py --mode final
