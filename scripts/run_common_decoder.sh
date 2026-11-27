#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
series=${SERIES_DIR:-runs/vision-series-20261128}
packed=${PACKED:-data-cache/language-packed-200m}
mkdir -p "$series"
exec 9>"$series/decoder.lock"
flock -n 9 || exit 1
[[ -s results/vision-full-20261128/selection-finalists.json && -s "$packed/dataset.json" ]]
export OMP_NUM_THREADS=2 PATH="$PWD/.venv-tools/git-package/usr/bin:$PATH"
shopt -s nullglob
runs=(runs/cp1-language-*)
if (( ${#runs[@]} == 0 )); then
    bash scripts/run_logged.sh cp1 .venv/bin/python -m training.language --data "$packed" --routing configs/language/motif-routing.json
    runs=(runs/cp1-language-*)
fi
summaries=(runs/cp1-language-*/summary.json)
if (( ${#summaries[@]} != 1 )); then echo "Inspect CP-1 run history and resume from the last verified checkpoint"; exit 1; fi
r=${summaries[0]%/summary.json}
[[ -s "$r/summary.json" && -s "$r/cp-1-language-200m.pt" ]] || { echo "Inspect the existing CP-1 run and resume from its latest verified checkpoint"; exit 1; }
.venv/bin/python - "$r" <<'PY'
import json,sys
from pathlib import Path
from analysis.language_curves import events
from data.language import CHECKPOINT_TARGETS, FINAL_CHECKPOINT, TRAIN_TARGETS, file_hash
run=Path(sys.argv[1]);end=json.loads((run/"summary.json").read_text())
if end["checkpoint"]!=FINAL_CHECKPOINT or end["target_tokens"]!=TRAIN_TARGETS: raise ValueError("incomplete CP-1")
parents=[run]
while parent_cp := json.loads((parents[-1]/"run.json").read_text()).get("resume_from"):
    parent=Path(parent_cp).parent
    if parent in parents: raise ValueError("cyclic resume history")
    parents.append(parent)
saved=[e for e in events(run) if e["event"]=="checkpoint" and e["target_tokens"]]
if [e["target_tokens"] for e in saved]!=list(CHECKPOINT_TARGETS): raise ValueError("incomplete checkpoint series")
for e in saved:
    if not any((p/e["path"]).exists() and file_hash(p/e["path"])==e["sha256"] for p in parents): raise ValueError(e["path"])
PY
if [[ ! -e results/language-loss-200m ]]; then
    bash scripts/run_logged.sh cp1-curves .venv/bin/python -m analysis.language_curves --run "$r" --output results/language-loss-200m
fi
