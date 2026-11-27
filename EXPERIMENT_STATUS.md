# Experiment status

Previous update: 2026-11-27 (KST). Vision B0 and its Ubuntu Pilot launcher are implemented. CPU model and manifest tests passed. ImageNet-100 materialization, RTX 5070 timing, training, and benchmarks are pending.

## 2026-11-28 KST — Ubuntu 호스트 사전 점검

- PR #2 원본 `7a094124ac20d838df7d71bc788d3cf8d6ec583a`의 B0 소스를 GitHub blob SHA와 대조해 작업 디렉터리에 복원했다. git 실행 파일과 기존 Mini-Motif-VL 실행 로그는 확인되지 않았다.
- `cat /etc/os-release`, `lspci -nn`, `cat /proc/driver/nvidia/version`, `nvidia-smi`, `df -h .` 실행. Ubuntu 26.04.1, RTX 5070 Laptop GPU (PCI 04:00.0), NVIDIA 커널 모듈 595.99.02, 여유 공간 약 113 GiB. 현재 셸에서 GPU 장치 파일이 보이지 않고 nvidia-smi 종료 코드 9.
- 진단용 기존 인터프리터 `PY=/home/wang/alkong-yakkong-baseline/.venv/bin/python`. `"$PY" -m training.environment --output runs/preflight-20261128-managed/environment.json` 종료 코드 1. Python 3.14.4, Torch 2.10.0+cu128, torchvision 0.25.0+cu128, CUDA available false. 호스트 증거는 같은 디렉터리의 `host.log`.
- GPU 실행 환경 후보는 Ubuntu 26.04의 프로젝트 전용 Python 3.12와 고정 PyTorch 2.7.1+cu128 / torchvision 0.22.1+cu128. GPU가 노출된 세션에서 OS 사용 확인 및 패키지 설치 후 `PYTHON_BIN=python3.12 bash scripts/run_b0_pilot.sh`로 재검증할 수 있다.
- 실험 단계는 환경 사전 점검에서 정지. 학습 0 step, 데이터 manifest·체크포인트·실험 CE·시간·VRAM·처리량 미측정. 12월 1일은 Pilot 근거로 판단 보류. 연구계획의 약 80 GPU시간은 사전 추정이며 데이터 준비와 검수는 별도다.

## 2026-11-28 KST — Vision 단일 축 비교 구현

- 코드 커밋 `ba57fb2c1b08f509642db4e1047aec36d79e7850`. B0 YAML SHA-256 `ff33560314bf0d5026583e521271dc5a723f213fbd26ffe0384fca81d907c12c`. A1/F1/F2/R1/R2/G0 고정 override와 후보별 실행 디렉터리·CP-1 경로를 공통 학습기에 추가. 실행 예시는 `python -m training.vision --variant a1 --pilot-steps 100`.
- `OMP_NUM_THREADS=2 "$PY" -m unittest discover -s tests -v` 실행. 12개 통과, CUDA 1개 건너뜀. 로그 `runs/preflight-20261128-managed/tests.log`. R1/R2 초기 테스트에서 post mapping의 stream 축 broadcast 오류를 발견하고 sublayer 출력을 명시적으로 확장한 뒤 전 비교군의 CPU forward/backward 통과.
- 동일 K/V pairing, mHC mapping과 초기값을 CPU에서 점검했다. 실제 GPU 커널·안정성·처리량, 복수 후보 Pilot, L1*/L2*, 나머지 실험과 제출 산출물은 대기 중이다.

## Prior state (2026-11-27)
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
