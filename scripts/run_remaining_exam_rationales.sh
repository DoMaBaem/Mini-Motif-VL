#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/runs/roofline-enabled/external-deps:$PWD"
py=.venv-tools/vlm-python/bin/python
run=runs/csat-rationale-20261207
res=results/csat-rationale-20261207
arc=data-cache/csat_vlm_answer_and_rationale_1950.zip
for model in smol varco; do
    mkdir -p "$run/$model"
    if [[ "$model" == smol ]]; then
        export HF_HUB_OFFLINE=1
    else
        unset HF_HUB_OFFLINE
        export HF_HUB_CACHE="$(cat runs/roofline-enabled/varco-cache.path)"
    fi
    if [[ ! -s "$run/$model/test.json" ]]; then
        "$py" -u -m training.external_exam_lora --model "$model" --rationale-archive "$arc" --output "$run" >>"$run/$model/training.log" 2>&1
    fi
    "$py" -u -m analysis.csat_rationale --run "$run/$model" --prior "runs/csat-external-lora/$model" --output "$res/$model.json" >>"$run/$model/control.log" 2>&1
done
mkdir -p "$run/c4"
"$py" -u -m training.student_exam_rationale --checkpoint runs/vlm-series-20261128/extra_sft-c4/cp-5-sft-5965b98d398b/cp-5-sft.pt >>"$run/c4/training.log" 2>&1
