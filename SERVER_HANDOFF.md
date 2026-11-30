# RTX 5070 Ubuntu 서버 실험 인수인계

## 최종 목표

RTX 5070이 장착된 Ubuntu 26.04.1 LTS 노트북에서 **Mini-Motif-VL 연구계획서에 포함된 전체 실험 코드를 완성하고 실제 실행한다.** 데이터 준비, 학습, 평가와 분석을 끝까지 수행하고, 실측 결과를 표·그래프로 정리해 최종 VLM 데모와 재현 가능한 소스까지 준비한다. B0 Pilot은 첫 GPU 검증 단계다. 이를 완료하면 결과를 기록하고 독립적으로 진행할 수 있는 후속 구현과 실험을 이어간다.

- [연구계획서](https://docs.google.com/document/d/1Pz29BPBFuvi40DFzrqL5UWG7N59czNQ2zUftlitu32E/edit), [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), [AGENTS.md](AGENTS.md)를 먼저 읽는다. 현재 구현·실측 상태는 작업 브랜치의 `EXPERIMENT_STATUS.md`와 실제 실행 로그에서 확인한다.
- 11월 28일 KST 인수인계 기준으로 B0와 Ubuntu Pilot 스크립트는 `vision-b0-pilot`의 [Draft PR #2](https://github.com/DoMaBaem/Mini-Motif-VL/pull/2)에 있다. 초기 구현 커밋은 `7a09412`다. CPU 테스트 9개 통과, CUDA 테스트 1개 건너뜀까지 확인했다. RTX 5070 실행, 실제 데이터 준비, Pilot 성능은 당시 미확인이다.
- 내부 실험 목표는 2026년 12월 1일, 예비 일정은 12월 2일이고 최종 과제 제출은 12월 9일 23:55 KST다. Pilot과 첫 실험의 시간·VRAM·처리량을 근거로 남은 일정과 병목을 다시 계산한다.

## 12월 1일 운영 상태

공통 LM의 200M 체크포인트와 Vision 13개를 완료했고, 세 Alignment 후보에서 C4를 선정했다. C4의 Joint와 Instruction SFT가 끝났다. 두 CP-5 분기의 공통 부모는 C4 CP-4이며 SHA-256은 `2038118b3db0b3db886f48b713ee9d5e06915a9dd09aaa25dcbf6db3e1557c06`이다. 데이터와 체크포인트는 대용량 볼륨에 있으며 저장소 루트의 상대 경로로 접근한다. [CP-4 실행](results/vlm-20261128/sft-c4.json) · [단계별 기록](EXPERIMENT_STATUS.md)

- 원천 정답 manifest는 `data-cache/multimodal/cp5-source.jsonl`이다. `.venv-tools/vlm-python/bin/python -m data.cp5_source --verify`로 토크나이저와 데이터·표본 순서·예산을 확인한다. 총 2,000개 고유 이미지 그룹, 106,463 targets, 125 updates다. [원천 데이터 감사](results/cp5-source.json)
- Full SFT는 `bash scripts/run_cp5_full.sh`로 별도 실행·재개한다. 진행 상황은 `tail -F runs/extra_sft-c4-latest.log`로 본다.
- 12월 1일에 Decoder 12층의 GDLA 투영 60개에 적용할 rank 8, alpha 16, dropout 0을 승인했다. `bash scripts/run_cp5_and_evaluation.sh`를 실행하면 완료된 Full 체크포인트를 검증·재사용하고 LoRA, 최종 평가와 제출 파일 생성을 이어간다. LoRA 로그는 `runs/lora-c4-latest.log`, 각 분기의 원시 지표와 체크포인트는 `runs/vlm-series-20261128/{extra_sft,lora}-c4/` 아래에 있다. [학습 설정](configs/multimodal/stages.json)

11월 29일 인수인계 당시 CP-1의 실시간 로그는 `runs/cp1-latest.log`였으며 멀티모달 데이터는 대용량 볼륨의 `multimodal-canonical-v2`에 고정했다. 저장소에서 같은 입력을 `data-cache/multimodal`로 읽는다.

## 체크아웃과 첫 GPU Pilot

1. 저장소 루트에서 `git status --short --branch`와 `git remote -v`로 위치와 로컬 변경을 확인하고 `git fetch origin`으로 최신 참조를 가져온다. 기존 체크아웃과 로그를 우선 활용한다. 작업 중인 변경이 다른 브랜치에 있을 경우 그대로 보존하고 필요하면 별도 worktree를 사용한다.
2. PR #2는 `56d4ba5`에서 병합됐다. 최신 `main`의 `EXPERIMENT_STATUS.md`와 `README.md`를 읽는다.
3. `cat /etc/os-release`, `nvidia-smi`, `python3 --version`, `df -h .`로 실제 Ubuntu 호스트, GPU 모델·VRAM·드라이버, Python, 여유 공간을 확인한다. 기존 `runs/`에서 이 실험 설정의 성공 결과나 진행 중인 실행을 먼저 확인하고 중복으로 실행하지 않는다.
4. 프로젝트용 Python 3.12 환경에서 `PYTHON_BIN=python3.12 bash scripts/run_b0_pilot.sh`를 실행한다. 기본 100 step이며 저장소의 `.venv`에서 의존성 설치, CUDA BF16 및 Window/Global SDPA 점검, 테스트, ImageNet-100 준비, 학습과 VAL 평가를 순서대로 진행한다. 데이터 준비와 장시간 작업은 로그를 확인하며 완료까지 진행한다.
5. 실패 시 `runs/b0-launch-*/console.log`, `environment.json`, 학습의 `error.txt`에서 실패 지점을 확인한다. 기존 캐시와 체크포인트를 보존한다. 재개 가능한 체크포인트가 있으면 README의 `--resume` 절차를 따른다. 호환성이나 코드의 재현 가능한 오류는 근거를 남기고 수정·재검증한다.

## 첫 Pilot에서 남길 증거

| 확인 항목 | 기록할 내용 |
| --- | --- |
| 실행 환경 | `runs/b0-launch-*/environment.json`의 GPU·VRAM, CUDA·PyTorch, BF16 점검, 선택된 SDPA 백엔드 및 폴백 여부 |
| 데이터 | `data-cache/imagenet100/dataset.json`의 소스 revision, 30,000/5,000/5,000 분할 개수와 manifest 해시 |
| Pilot | `runs/b0-pilot-*/summary.json`, `metrics.jsonl`, 체크포인트의 정확한 경로와 코드 커밋. 완료 step, img/s, GPU 메모리 피크, Train/VAL 시간과 VAL CE 및 Top-1 |
| 다음 결정 | 실측값을 근거로 B0 본학습 소요를 추정하고, 다른 Variant와 나머지 파이프라인의 미측정 비용을 밝혀 12월 1일 목표와 12월 2일 예비 일정을 판단 |

공통 LM은 `configs/language/motif-routing.json`의 확정된 MoE 계수를 사용한다. 1층 Dense, 2층 2.4e-4, 3–5층 2e-4, 6–12층 1e-4, bias update 1e-3. Alignment부터는 `configs/multimodal/stages.json`에 따라 20K/10K/10K를 각각 한 번 순회하고 CP-5 분기는 같은 유효 target-token 예산을 사용한다. 동일 Alignment scheduler 및 동결 정책을 유지하고 추가 epoch는 별도 제안한다.

## 전체 실행 범위

| 단계 | 작업과 완료 조건 |
| --- | --- |
| 공통 환경과 데이터 | 고정 YAML, 공통 학습·평가 코드와 재개 기능을 완성한다. Vision·언어·멀티모달·벤치마크 데이터를 준비하고 소스 revision, 분할 ID·해시와 중복 제거·누수 검사 결과를 기록한다. |
| Vision Pilot과 통제 실험 | B0·A1·R1·R2 Pilot을 실행한다. 모듈별 shape, forward/backward, 수치 안정성과 커널 폴백을 검증한다. 계획서 기준으로 목표 Loss `L1*`, `L2*`를 고정한 뒤 B0/A1/F1/F2/R1/R2, VAL에서 정해지는 조합 C1–C4와 Global G0/G*, 비증류 DeiT-S/16을 승인된 예산으로 학습·비교한다. |
| Tokenizer와 Language CP-1 | SuperBPE 32K를 학습하고 정해진 비교군에 대해 동일 held-out 문서에서 압축·복원 지표를 계산한다. 공통 GDLA/MoE Decoder를 Random Init부터 학습하고 140M 한국어와 60M 영어 target tokens를 학습한다. 전체 200M 기준 5% 선형 warmup과 cosine decay, 10M 간격 VAL, 10/20/50/75/100/150/200M 체크포인트를 사용한다. 마지막 200M이 CP-1이다. 환산 35.23시간, 예산 40시간. |
| Multimodal Alignment CP-2 | Vision 상위 2개와 B0에 동일 CP-1 Language 및 Connector 초기화를 적용한다. Vision·Decoder 동결, Connector 학습과 입력 gradient 경로를 검증하고, 지정한 VAL 기준으로 최종 구조를 고른다. |
| Joint CP-3와 Instruction SFT CP-4 | 최종 구조로 계획서 데이터·예산의 Joint Training과 Instruction SFT를 실제 실행한다. 응답 Loss 마스크와 학습량을 검증하고 두 체크포인트를 저장한다. |
| CP-5 Full SFT와 LoRA SFT | 동일 CP-4와 같은 원천 정답 2,000개, Seed 42, 1 epoch, 동일 LR 및 노출 순서에서 전체 가중치 갱신과 어댑터 갱신을 비교한다. 각 분기의 학습 파라미터 수, VAL CE, 시간과 최대 VRAM을 기록한다. |
| 최종 평가 | 구조와 데모 체크포인트를 VAL에서 확정한 후, 고정 ID로 ImageNet-100 및 내부 LM/VLM Test와 KoBEST, KMMLU, TextVQA, DocVQA, K-MMBench 평가를 실행한다. 공식 채점 방식, 비교 모델, 실패·누락 처리 규칙은 계획서를 따른다. |
| 분석과 최종 산출물 | 실제 로그를 바탕으로 계획서 3장의 표·그래프를 생성한다. Loss·토큰 효율, Rank·Entropy, Landscape·Outlier, GPU 비용 등 승인 지표를 분석하고 실측값과 미측정 항목을 표시한다. 최종 VLM 데모, 실행 명령이 포함된 README, 소스·데이터 경로, 체크포인트와 결과물 위치를 정리한다. |

## 실행과 기록 기준

- 승인된 아키텍처·데이터 분할·Seed 42·200M target tokens·체크포인트 체계를 유지한다. Student는 From Scratch로 학습한다. MOPD와 선택적 자체 도메인 확장은 현재 실험 범위에서 제외한다.
- B0 100 step은 warmup 구간이다. 전체 Vision Pilot에서 계획서의 조건을 충족한 근거로 `L1*`, `L2*`를 고정한다. Test는 최종 선택 후 정해진 평가에만 사용한다.
- 실험은 완료까지 로그와 상태를 확인하고, 실패하면 원인을 파악해 안전하게 재개한다. 동일 설정으로 정상 완료한 실행과 검증된 캐시·체크포인트를 재사용한다. 단계마다 `EXPERIMENT_STATUS.md`에 코드 커밋, 설정과 데이터 해시, 실제 처리량·시간·VRAM, 체크포인트·로그 경로, 이슈 및 다음 단계를 남긴다.
- Alignment/Joint/SFT 및 MoE는 위 확정 설정을 사용한다. 추가 epoch는 VAL 결과에 따라 별도 실험으로 제안한다. 일정이나 호환성 때문에 승인 조건을 바꿔야 할 때도 변경 전에 확인한다. 답변 대기 중에는 의존하지 않는 작업을 계속한다.
- 원본 데이터, 전체 학습 로그, 대용량 체크포인트와 인증 정보는 리포지터리에 올리지 않는다. 구현과 재현에 필요한 변경은 브랜치와 PR로 관리하고 검증 증거가 있는 변경을 병합한다.

## 현재 서버의 체크포인트 볼륨

2026-11-28 15:39 KST부터 Decoder와 후속 VLM 체크포인트는 `/mnt/mini-motif-storage/Mini-Motif-VL/runs/`에 저장한다. 저장소의 `runs/cp1-language-299ca2b2f83b`와 `runs/vlm-series-20261128`가 각각 해당 경로에 연결되어 기존 학습·평가 명령을 그대로 사용한다. Decoder의 `metrics.jsonl`은 원래 파일과 연결되어 있다. 실시간 로그 명령은 `tail -F runs/cp1-latest.log`이다.

재부팅 후에는 `findmnt -M /mnt/mini-motif-storage`로 ext4 파티션 `/dev/nvme0n1p4`의 마운트를 확인한다. 마운트가 필요하면 이 서버의 저장소 루트에서 `bash runs/storage-setup/mount-checkpoint-volume.sh`를 실행한 뒤 `df -h runs/cp1-language-299ca2b2f83b/`로 볼륨을 확인한다. Decoder를 재개할 때는 기존 체크포인트의 해시와 원 학습 코드·환경을 대조한다.
