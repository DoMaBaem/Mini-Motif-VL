#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
py=.venv-tools/vlm-python/bin/python
data=${MM:-data-cache/multimodal}
work=${VLM_RUNS:-runs/vlm-series-20261128}
mkdir -p "$work"
exec 9>"$work/final.lock"
flock -n 9 || exit 1
export PATH="$PWD/.venv-tools/git-package/usr/bin:$PATH" OMP_NUM_THREADS=2
bash scripts/run_logged.sh cp5-source "$py" -m data.cp5_source --data "$data"
"$py" scripts/run_vlm_series.py --phase cp5-full --data "$data" --runs "$work"
