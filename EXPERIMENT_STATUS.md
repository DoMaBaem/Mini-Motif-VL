# Experiment status

Updated: 2026-11-27 (KST). Vision B0 and its Ubuntu Pilot launcher are implemented. CPU model and manifest tests passed. ImageNet-100 materialization, RTX 5070 timing, training, and benchmarks are pending.

## Current state
| Milestone | Status | Evidence |
|---|---|---|
| Research specification | Reviewed | Three main branch handoff files at `916565d` and the 51-page PDF exported from the linked Google Doc. Inspected architecture figures, initialization and metrics equations. |
| GitHub handoff | B0 implementation staged for review | `vision-b0-pilot` branch / PR history |
| GPU/environment verification | RTX 5070 pending | Windows Python 3.10.22, Torch 2.14.1+cpu / torchvision 0.29.2+cpu, CUDA unavailable. Run `python -m training.environment` on Ubuntu. |
| Dataset manifests / splits | Preparation implemented | `data/imagenet100.py` verifies immutable source revision, class quotas and decoded-RGB overlaps. Actual data counts and hashes pending. |
| Vision baseline + unit tests | CPU verified | `python -m unittest discover -s tests -v`: 9 pass, 1 CUDA test skipped. B0/classifier forward, backward, tiles, RoPE, explicit attention equivalence, checkpointed gradients and resume primitives. |
| Pilot / threshold selection | Runner ready, experiment pending | `bash scripts/run_b0_pilot.sh` defaults to 100 steps. No `L1*`/`L2*` yet. |
| Vision ablations + DeiT | Pending | — |
| SuperBPE / tokenizer comparison | Pending | — |
| Decoder 100M tokens | Pending | — |
| Alignment / final structure | Pending | — |
| Joint / SFT | Pending | — |
| Teacher generation / CP-5 comparison | Pending | — |
| Final benchmark and analysis | Pending | — |
| Demo / presentation / video | Pending | — |
| MOPD follow-up | Deferred, not approved core scope | PROJECT_CONTEXT.md |

## Next action
- On the RTX 5070 run `bash scripts/run_b0_pilot.sh`. Archive environment, dataset manifest hashes, metrics, summary and checkpoint IDs from the first run.
- Verify measured training/VAL cost and GPU utilization before estimating the schedule. Implement A1/F1/F2/R1/R2 and run the planned multi-candidate pilot before freezing loss targets.
- Prepare tokenizer/corpus work independently; verify official code and licenses.
- Pilot before full experiments; resolve pending stage step budgets and MoE auxiliary settings.

## Pending decisions / measurements
| Item | Value |
|---|---|
| Actual total / trainable / active params | B0 + classification head 14,496,740 (total/trainable, counted from instantiated model). Full VLM pending. |
| GPU VRAM / BF16 / backend | — |
| Pilot tokens/s and images/s | — |
| Target loss L1*, L2* | — |
| Alignment / Joint / SFT exact epochs or steps | Not yet fixed |
| MoE auxiliary loss coefficient and routing details | Verify official implementation, then fix |
| Actual data revisions / sample counts / dedup | — |
| Best Vision architecture / aligned checkpoint | — |
| Best demo checkpoint | — |

## Checkpoint ledger
| ID | Description | Path / hash | Status |
|---|---|---|---|
| CP-0 | Initial weights | — | Pending |
| CP-1 Vision | Per-candidate classification pretraining | — | Pending |
| CP-1 Language | Common 100M decoder | — | Pending |
| CP-2 | Selected aligned VLM | — | Pending |
| CP-3 | Joint | — | Pending |
| CP-4 | Instruction SFT | — | Pending |
| CP-5-SFT | Matched-budget extra SFT | — | Pending |
| CP-5-KD | Matched-budget response KD | — | Pending |
| CP-6 | Optional domain extension | — | Deferred |

## Run log template
| Run ID | Commit / config / manifest hash | Started / ended KST | Status | VAL / measured cost | Artifact |
|---|---|---|---|---|---|
| — | — | — | Not run | — | — |

## Error and decision log
| Date | Component | Symptom / error | Cause | Fix | Verification |
|---|---|---|---|---|---|
| 11/27 | Ubuntu SSH | TCP connection to SSH port returned permission denied in the managed Windows session, before login | Remote socket unavailable in this session | Ubuntu launcher and local CPU checks | RTX 5070 preflight remains pending |
| 11/27 | Git clone | Windows HTTPS clone failed during host resolution | Local networking unavailable | Worked from the verified main tree and used GitHub for branch and PR | Source changes isolated to the feature branch |
| 11/27 | Windows Bash | Git Bash reported NT object access denied | Shell could not start in the managed session | Ubuntu launcher retained for execution on the laptop | Shell launch remains pending on Ubuntu |
| 11/27 | Vision default details | Fields unspecified by plan | B0 requires concrete numeric and layout choices | RoPE θ=10,000 with disjoint row/column halves and full-grid coordinates, unshifted non-overlapping 7×7 tiles, RMS eps 1e-6, separate head-width Q/K RMS scales shared across heads, bias-free transformer projections, biased patch/head, no extra final norm | CPU RoPE/window/reference attention and initialization tests pass |
| 11/27 | Source review | Upstream targets B200 and has distributed custom kernels | Reference platform differs from the target laptop | Reviewed Motif report, MIT code at `f2cad411` and Microsoft V2. B0 uses native PyTorch; role-wise init follows plan §2.4. | Upstream GDLA/mHC/PolyNorm implementation remains pending | — |

## Schedule (original target, not a guarantee)
11/27 data/tokenizer/code/pilot; 11/28 individual Vision and DeiT; 11/29 combinations/global and common Decoder; 11/30 alignment/joint/SFT/teacher generation; 12/01 CP-5 comparison, evaluation, analysis and result preparation. 12/09 23:55 course deadline. Actual timings must be updated from measurements. No automatic budget reduction policy.
