#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."

if [[ ${MINI_MOTIF_LOG_STAGE:-} != b0-pilot || -z ${MINI_MOTIF_LOG_DIR:-} ]]; then
    exec bash scripts/run_logged.sh b0-pilot bash scripts/run_b0_pilot.sh "$@"
fi
run_log="$MINI_MOTIF_LOG_DIR"
trap 'echo "B0 runner failed at line $LINENO (exit $?). Logs: $run_log" >&2' ERR
echo "Runner logs: $run_log"

pilot_steps="${PILOT_STEPS:-100}"
dataset="${IMAGENET100_DIR:-data-cache/imagenet100}"
if [[ ! -x .venv/bin/python ]]; then
    "${PYTHON_BIN:-python3}" -m venv .venv
fi
python_exec=.venv/bin/python

if ! "$python_exec" -c 'import importlib.metadata as m; assert m.version("torch") == "2.7.1+cu128" and m.version("torchvision") == "0.22.1+cu128"' 2>/dev/null; then
    "$python_exec" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
fi
"$python_exec" -m pip install -r requirements-vision.txt
"$python_exec" -m training.environment --output "$run_log/environment.json"
"$python_exec" -m unittest discover -s tests -v
if [[ ! -f "$dataset/dataset.json" ]]; then
    "$python_exec" -m data.imagenet100 --output "$dataset" --revision "${IMAGENET100_REVISION:-main}"
elif [[ -n "${IMAGENET100_REVISION:-}" ]]; then
    "$python_exec" -c 'import json, sys; assert json.load(open(sys.argv[1]))["revision"] == sys.argv[2], "cached dataset revision differs"' "$dataset/dataset.json" "$IMAGENET100_REVISION"
fi
"$python_exec" -m training.vision --data "$dataset" --pilot-steps "$pilot_steps"
