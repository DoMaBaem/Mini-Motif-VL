# Experiment status

Updated: 2026-11-27 (KST). Initial handoff only; no implementation, data download, training or benchmark run has been verified. All performance values are unmeasured.

## Current state
| Milestone | Status | Evidence |
|---|---|---|
| Research specification | Complete | PROJECT_CONTEXT.md + linked Google Docs plan |
| GitHub handoff | Documentation prepared | This PR / commit history |
| GPU/environment verification | Pending | — |
| Dataset manifests / splits | Pending | — |
| Vision baseline + unit tests | Pending | — |
| Pilot / threshold selection | Pending | — |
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
- Confirm actual execution environment (RTX 5070 Ubuntu or explicitly approved alternative), GPU VRAM, driver/CUDA/PyTorch versions, disk and dataset access.
- Create config-driven project skeleton and B0 module/unit tests; prepare fixed ImageNet100 manifests.
- Prepare tokenizer/corpus work independently; verify official code and licenses.
- Pilot before full experiments; resolve pending stage step budgets and MoE auxiliary settings.

## Pending decisions / measurements
| Item | Value |
|---|---|
| Actual total / trainable / active params | — |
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
| — | — | No experiment errors recorded yet | — | — | — |

## Schedule (original target, not a guarantee)
11/27 data/tokenizer/code/pilot; 11/28 individual Vision and DeiT; 11/29 combinations/global and common Decoder; 11/30 alignment/joint/SFT/teacher generation; 12/01 CP-5 comparison, evaluation, analysis and result preparation. 12/09 23:55 course deadline. Actual timings must be updated from measurements. No automatic budget reduction policy.
