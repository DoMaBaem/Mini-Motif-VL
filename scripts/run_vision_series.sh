#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv-tools/git-package/usr/bin:$PWD/.venv/bin:$PATH"
export OMP_NUM_THREADS=2
series=${SERIES_DIR:-runs/vision-series-20261128}
mkdir -p "$series"
exec 9>"$series/queue.lock"
flock -n 9 || exit 1
variants=$(.venv/bin/python -c 'import json;print(" ".join(json.load(open("configs/vision/comparison_protocol.json"))["variants"]))')
for variant in $variants; do
    report="results/vision-full-20261128/$variant.json"
    if [[ -f "$report" ]]; then continue; fi
    tag="$variant-full"
    shopt -s nullglob
    existing=(runs/"$variant"-full-2*)
    if (( ${#existing[@]} == 0 )); then
        bash scripts/run_logged.sh "$tag" .venv/bin/python -m training.vision --variant "$variant" --full
        existing=(runs/"$variant"-full-2*)
    fi
    if (( ${#existing[@]} != 1 )); then echo "Inspect run history for $variant"; exit 1; fi
    dir=${existing[0]}
    [[ -f "$dir/summary.json" ]] || { echo "Inspect incomplete training at $dir before resuming"; exit 1; }
    bash scripts/run_logged.sh "$tag-results" .venv/bin/python -m analysis.vision_metrics --run "$dir" --checkpoint "$dir/cp-1-vision-$variant.pt" --output "$report" --profile
    echo "Verified $variant in $report"
done
