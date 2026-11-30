# Coding agent instructions

Read PROJECT_CONTEXT.md and EXPERIMENT_STATUS.md before work; use linked research plan/PDF for formulas and exact settings. This is a research implementation, not a pretrained-model fine-tuning demo.

## Non-negotiable rules

- Preserve approved architecture, dataset splits, Seed 42, 200M next-token targets (140M KO / 60M EN) and CP flow. Do not silently shrink budgets, change models, add GRPO, use pretrained Student weights, or select on Test.
- Treat estimated parameter count, GPU hours, throughput and result placeholders as estimates/unknowns. Never invent runs, scores, logs or artifacts.
- Verify local GPU access, CUDA/PyTorch/BF16/FlashAttention support and actual VRAM before launching; Work cloud environment is not automatically the user's RTX 5070. Never claim remote execution without evidence.
- Check official Motif commit and Differential V2 implementation for precise math; attribute reused code, review licenses and dataset terms. Record mismatches instead of silently approximating. No credentials, private datasets, raw copyrighted corpora or huge weights in git.
- Keep fixed settings in typed configs/YAML with shared defaults and explicit ablation overrides. Separate RNG streams, reuse shared init and fixed manifests. Save actual config/hash, code revision, data revision, environment, seed, timing, and checkpoint provenance per run.
- Use configs/language/motif-routing.json and configs/multimodal/stages.json. Layer 1 is dense. For student layers 2, 3–5 and 6–12 use 2.4e-4, 2e-4 and 1e-4 respectively, with routing bias rate 1e-3. Keep task CE separate from sequence-wise auxiliary and report expert load and entropy. Run one epoch each of Alignment/Joint/SFT, match the CP-5 source answers, exposure order, target budgets and LR schedule and propose any additional epoch separately. Vision thresholds were fixed at 4.50 and 4.00 before B0 full training.
- Do not treat optional domain adaptation or future MOPD as approved mandatory experiment.

CP-1 Language uses the 200M checkpoint. Save 10/20/50/75/100/150/200M, run VAL every 10M, and calculate the 5% linear warmup and cosine decay over the full run. Keep tokenizer training at 200 MiB / 32K vocabulary and VAL/Test at 0.5M targets each.

For CP-2 through CP-5 use the verified canonical-question dataset. Preserve original prompts. Compare external blocked question bodies separately from decoded-image/group holdouts. CP-5 uses previously observed Train image groups and questions unseen on the same image at both Joint and SFT.

Use the source `answer` field from the verified `data-cache/multimodal/cp5-source.jsonl`. Both branches use the same C4 CP-4, 2,000 unique image groups and 106,463 effective targets including EOS over 125 updates. Validate question order, per-exposure target counts, seed, tokenizer, validation set and LR schedule against the audit. Run the approved Full SFT baseline with `bash scripts/run_cp5_full.sh`. The proposed LoRA settings (rank 8, alpha 16, dropout 0 for 60 GDLA projections) require explicit user approval. Only after approval use `bash scripts/run_cp5_and_evaluation.sh` to resume the comparison, evaluation and submission pipeline. Keep original parameters and expert routing bias frozen for LoRA. [Source audit](results/cp5-source.json) · [Stage settings](configs/multimodal/stages.json)

For language evaluation encode the fixed context and continuation independently, preserving the official delimiter.

## Implementation order

1. Environment check + project skeleton, reproducible dataset manifests, config validation.
2. Baseline Vision and common modules; unit tests for dimensions, RoPE/masks/windows, gradients, Differential pairings, mHC mapping/Sinkhorn/schedule, PolyNorm.
3. Pilot B0/A1/R1/R2 (100–200 steps is initial diagnostic guidance, not full experiment); estimate actual throughput and VRAM, fix comparison thresholds. Run all approved candidates with matched budgets.
4. Tokenizer, common GDLA/MoE decoder, LM pretrain; test causal masking, routing/top-k, loss/packing, checkpoint resume. Validate shared embedding, total/trainable/active counts.
5. Connector + VLM, verify frozen parameter gradients and nonzero Connector gradient through frozen Decoder. Run Joint, Instruction SFT and the matched Full/LoRA comparison. Test answer masking, frozen parameters and buffers, adapter merge parity and exact checkpoint resume.
6. Evaluate official metrics with fixed IDs, failures counted. Profile and create figures from logged real results. Demo using actual model.
7. Update README/model card and deliver source archive, data paths, results and demo. Preserve unresolved limitations.

## Project layout
- configs/, models/, data/ (scripts/manifests only), tokenizer/, training/, evaluation/, analysis/, experiments/, tests/, notebooks/, demo/
- checkpoints/ and raw data/logs ignored by git; store large artifacts externally with hashes/paths. results/ for compact verified summaries.
- Python modules and CLI scripts rather than monolithic notebook; notebooks for inspection/plotting. Add requirements/lock file after environment verification.
- Each candidate should share train/eval code. Validate YAML and fail explicitly if unsupported configuration. Do not substitute approximate kernels without labeling and equivalence test.

## Logging / reproducibility
- JSONL/CSV: step, epoch, split, CE, auxiliary loss, LR, grad norm, cumulative image exposures/visual/text/target tokens, time, VRAM, throughput.
- Atomic checkpoint + optimizer/scheduler/RNG/data cursor as applicable. Verify resume. Never overwrite completed run artifacts; unique run IDs.
- Rank/entropy/outlier hooks use fixed sample IDs/checkpoints; map capture separate from timing. No Test access during selection.
- Record error message, root cause, attempted fix, verified outcome (course problem-solving criterion). Record actual versions/commands and any failed or skipped tests.
- Maintain EXPERIMENT_STATUS.md after each milestone with evidence paths and next task. Use branches/PRs and focused commits; do not force push or overwrite unrelated changes. Only report merge when confirmed.
- Final output in Korean where appropriate; plan/report descriptions use concise bullet/noun style, settings tables, results separate from methods.
