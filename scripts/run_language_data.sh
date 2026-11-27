#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=4
series=${SERIES_DIR:-runs/vision-series-20261128}
mkdir -p "$series"
exec 9>"$series/language-data.lock"
flock -n 9 || exit 1
docs=data-cache/language-documents-200m
toks=data-cache/tokenizers-200m
py=.venv-tools/vlm-python/bin/python
run() { bash scripts/run_logged.sh "$@"; }
if [[ ! -f "$docs/manifest.json" ]]; then
    run language-documents "$py" -m data.prepare_documents --output "$docs" --benchmarks data-cache/benchmark-inputs
fi
for recipe in super32 bpe32 super64; do
    if [[ ! -f "$toks/$recipe/recipe.json" ]]; then
        run "tokenizer-$recipe" .venv-tools/superbpe-python/bin/python -m tokenizer.train --documents "$docs" --output "$toks/$recipe" --recipe "$recipe"
    fi
    if [[ "$recipe" == super32 && ! -f data-cache/language-packed-200m/dataset.json ]]; then
        run language-packing "$py" -m data.language --documents "$docs" --tokenizer "$toks/$recipe/tokenizer.json" --output data-cache/language-packed-200m
    fi
done
ref=$("$py" -c 'from huggingface_hub import hf_hub_download;from tokenizer.reference import REPO,REVISION;print(hf_hub_download(REPO,"tokenizer.json",revision=REVISION,local_files_only=True))')
if [[ ! -f results/tokenizer-comparison-200m.json ]]; then
    run tokenizer-comparison "$py" -m tokenizer.compare --documents "$docs" --bpe32 "$toks/bpe32/tokenizer.json" --super32 "$toks/super32/tokenizer.json" --super64 "$toks/super64/tokenizer.json" --motif "$ref" --output results/tokenizer-comparison-200m.json
fi
