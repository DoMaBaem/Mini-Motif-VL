# RTX 5070 Ubuntu 서버 작업 인수인계

## 최초 목표

2026년 11월 28일 KST 기준. RTX 5070이 장착된 Ubuntu 22.04 노트북에서 Mini-Motif-VL의 **B0 Pilot 100 step을 실제로 실행**하고 결과와 재현 정보를 기록한다.

- [연구계획서](https://docs.google.com/document/d/1Pz29BPBFuvi40DFzrqL5UWG7N59czNQ2zUftlitu32E/edit), [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), [AGENTS.md](AGENTS.md)를 읽고 실험 조건을 유지한다.
- B0 코드와 최신 실험 상태는 `vision-b0-pilot`의 [Draft PR #2](https://github.com/DoMaBaem/Mini-Motif-VL/pull/2)에 있다. 초기 구현 커밋은 `7a09412`다. CPU 단위 테스트 9개 통과, CUDA 테스트 1개 건너뜀까지 확인했다. 실제 GPU 실행, 데이터 준비와 Pilot은 당시 미검증이었다.
- 내부 목표는 12월 1일이고 과제 제출은 12월 9일 23:55 KST다. 일정 판단에는 실측값을 사용한다.

## 체크아웃과 실행

1. 저장소 루트에서 `git status --short --branch`와 `git remote -v`로 위치와 로컬 변경을 확인하고 `git fetch origin`으로 최신 참조를 가져온다. 기존 체크아웃과 로그를 우선 활용한다. 작업 중인 변경이 다른 브랜치에 있을 경우 그대로 보존하고 필요하면 별도 worktree를 사용한다.
2. PR #2가 아직 열려 있으면 `vision-b0-pilot` 브랜치로 이동한다. 로컬 브랜치가 없으면 `git switch --track origin/vision-b0-pilot`로 만든다. 이후 이미 코드가 병합됐다면 최신 `main`에서 실행한다. 현재 브랜치의 `EXPERIMENT_STATUS.md`와 `README.md`를 읽는다. 작업 브랜치에서도 인수인계 문서는 `git show origin/main:SERVER_HANDOFF.md`로 읽을 수 있다.
3. `cat /etc/os-release`, `nvidia-smi`, `python3 --version`, `df -h .`로 실제 Ubuntu 호스트, GPU 모델·VRAM·드라이버, Python, 여유 공간을 확인한다. 기존 `runs/`에서 이 실험 설정의 성공 결과나 진행 중인 실행을 먼저 확인하고 중복으로 실행하지 않는다.
4. 여기서 `bash scripts/run_b0_pilot.sh`를 실행한다. 기본 100 step이며 저장소의 `.venv`에서 의존성 설치, CUDA BF16 및 Window/Global SDPA 점검, 테스트, ImageNet-100 준비, 학습과 VAL 평가를 순서대로 진행한다. 데이터 준비와 장시간 작업은 로그를 확인하며 완료까지 진행한다.
5. 실패 시 `runs/b0-launch-*/console.log`, `environment.json`, 학습의 `error.txt`에서 실패 지점을 확인한다. 기존 캐시와 체크포인트를 보존한다. 재개 가능한 체크포인트가 있으면 README의 `--resume` 절차를 따른다. 호환성이나 코드의 재현 가능한 오류는 근거를 남기고 수정·재검증한다.

## 완료 증거

| 확인 항목 | 기록할 내용 |
| --- | --- |
| 실행 환경 | `runs/b0-launch-*/environment.json`의 GPU·VRAM, CUDA·PyTorch, BF16 점검, 선택된 SDPA 백엔드 및 폴백 여부 |
| 데이터 | `data-cache/imagenet100/dataset.json`의 소스 revision, 30,000/5,000/5,000 분할 개수와 manifest 해시 |
| Pilot | `runs/b0-pilot-*/summary.json`, `metrics.jsonl`, 체크포인트의 정확한 경로와 코드 커밋. 완료 step, img/s, GPU 메모리 피크, Train/VAL 시간과 VAL CE 및 Top-1 |
| 다음 결정 | 실측값을 근거로 B0 본학습 소요를 추정하고, 다른 Variant와 나머지 파이프라인의 미측정 비용을 밝혀 12월 1일 목표 가능성을 판단 |

검증 증거와 해결한 오류를 현재 작업 브랜치의 `EXPERIMENT_STATUS.md`에 반영한다. 이 100 step은 본학습 스케줄의 warmup 구간이므로 목표 loss나 구조를 확정하는 데 사용하지 않는다. 누수가 없도록 고정 분할을 유지하고 Test는 최종 평가까지 보류한다. 일정 문제로 아키텍처, 배치, 데이터 또는 예산 조정이 필요하면 변경 전에 근거와 선택지를 사용자에게 전달한다. 원본 데이터, 전체 학습 로그, 체크포인트, 인증 정보는 리포지터리에 올리지 않는다.
