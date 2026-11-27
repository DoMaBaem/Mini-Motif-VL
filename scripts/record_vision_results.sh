#!/usr/bin/env bash
# Preserve measured results as each trainer finishes, including after reconnecting.
set -eu -o pipefail
cd "$(dirname "$0")/.."
results=results/vision-full-20261128
series=${SERIES_DIR:-runs/vision-series-20261128}
mkdir -p "$series/verified"
exec 9>"$series/record.lock"
flock -n 9 || exit 1
while true; do
    for variant in b0 a1 f1 f2 r1 r2 deit-s16 c1 c2 c3 c4 g0 gstar; do
        record="$series/verified/$variant.json"
        if [[ ! -e "$record" && -s "$results/$variant.json" ]]; then
            # A just-created report may still be flushing. Retry it on the next poll.
            if .venv/bin/python -m analysis.vision_milestone --results "$results" --variant "$variant" > "$record.tmp"; then
                mv "$record.tmp" "$record"
                echo "$(date -Is) $variant verified"
            else
                echo "$(date -Is) $variant pending verification" >&2
            fi
        fi
    done
    if [[ -s "$results/selection-finalists.json" ]]; then
        pending=0
        for report in "$results"/*.json; do
            file=${report##*/}
            [[ "$file" == selection-* || -s "$series/verified/$file" ]] || pending=1
        done
        [[ "$pending" == 1 ]] || break
    fi
    sleep 20
done
