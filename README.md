# Mini-Motif-VL

시각지능학습 기말 프로젝트. Motif-3 기반 소형 비전·언어 모델의 구조와 학습 효율 비교 및 응답 증류 실험.

## RTX 5070 Ubuntu에서 B0 Pilot 실행

저장소의 `vision-b0-pilot` 브랜치를 받은 뒤 Ubuntu 22.04에서 실행한다. 기존 체크아웃은 해당 브랜치를 먼저 가져온다.

```bash
git clone --branch vision-b0-pilot https://github.com/DoMaBaem/Mini-Motif-VL.git
cd Mini-Motif-VL
bash scripts/run_b0_pilot.sh
```

- 비공개 저장소이므로 Ubuntu에서 GitHub 인증이 필요할 수 있다.
- `python3 -m venv`에 필요한 패키지가 없으면 Ubuntu에서 `sudo apt install python3-venv`를 실행한다.
- 첫 실행에서 전용 `.venv`에 PyTorch 2.7.1·torchvision 0.22.1 CUDA 12.8 휠을 설치한다. NVIDIA 드라이버는 사전 설치가 필요하다. 이 경로에서는 별도 CUDA Toolkit 없이 PyTorch 휠의 CUDA 런타임을 사용한다.
- Launcher가 실제 CUDA BF16과 Window/Global SDPA의 forward·backward를 확인하고 단위 테스트를 실행한다. PyTorch 내장 FlashAttention을 우선 확인하며, 유효한 SDPA 경로와 실패 이유를 기록한다.
- ImageNet-100을 처음 받으려면 인터넷과 로컬 캐시 공간이 필요하다. 소스 revision을 고정하고 원본 순서의 행 ID와 디코딩 RGB 해시를 기록한다. 사용 조건은 [ImageNet-100 데이터셋 카드](https://huggingface.co/datasets/clane9/imagenet-100)의 Licensing Information을 따른다.

## 실행 기록

| 경로 | 내용 |
|---|---|
| `runs/b0-launch-*/environment.json`, `console.log` | GPU·VRAM·CUDA·PyTorch·BF16·SDPA 결과, 다운로드와 테스트 로그 |
| `data-cache/imagenet100/dataset.json` | 원천 revision, 클래스별 고정 30K/5K/5K 분할을 식별하는 manifest 해시 |
| `runs/b0-pilot-*/run.json`, `metrics.jsonl` | 설정·코드·데이터 버전, Train/VAL CE, VAL Top-1, 누적 patch tokens, 시간·VRAM |
| `runs/b0-pilot-*/summary.json` | 실제 처리량·메모리·학습 경과 시간, 단일 B0 본학습 시간 추정 |
| `runs/b0-pilot-*/*.pt` | CP-0 및 50 step 단위와 마지막 Pilot 체크포인트 |
| `runs/b0-pilot-*/error.txt` | Python 실행 오류와 traceback |

기본 Pilot은 100 optimizer steps이며 `PILOT_STEPS=200 bash scripts/run_b0_pilot.sh`로 200 steps를 진단할 수 있다. Pilot에서도 마이크로배치 16과 본학습의 LR 스케줄을 사용하므로 100–200 steps는 warmup 구간이다. 마지막 Pilot VAL은 진단용이다. 구조 선정과 목표 loss 고정에는 별도 비교 VAL 근거가 필요하다. `summary.json`의 본학습 시간 추정은 B0의 실측 img/s와 VAL 시간을 바탕으로 하며 초기 설정·다운로드·체크포인트 저장 시간은 빠진다.

같은 환경과 설정에서 기존 Pilot 체크포인트로 재개할 수 있다. 재개 실행은 새 디렉터리에 기록한다.

```bash
.venv/bin/python -m training.vision --pilot-steps 100 --resume runs/<pilot-run>/step-000050.pt
```

## 연구 명세

- [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) 실험 명세
- [AGENTS.md](AGENTS.md) 구현·실험 기록 규칙
- [EXPERIMENT_STATUS.md](EXPERIMENT_STATUS.md) 검증 증거와 단계별 진행 상황
- [연구계획서](https://docs.google.com/document/d/1Pz29BPBFuvi40DFzrqL5UWG7N59czNQ2zUftlitu32E/edit)
- [Motif 3 기술보고서](https://arxiv.org/abs/2608.09119), [Motif 공식 구현 기준 커밋](https://github.com/MotifTechnologies/motif3-training-example/tree/f2cad4115bde073bc61dead4dce8db9711db0ab6), [Microsoft Differential Transformer V2](https://huggingface.co/blog/microsoft/diff-attn-v2)

## 현재 Ubuntu에서 Python 선택

기본 Python 3.14에는 고정된 PyTorch 2.7.1+cu128 휠이 없다. GPU가 보이는 셸에서 Python 3.12가 설치되어 있다면 새 프로젝트 환경을 다음과 같이 만들고 실행할 수 있다. 기존 `.venv`가 있으면 launcher는 그 환경을 재사용한다.

```bash
nvidia-smi -L
PYTHON_BIN=python3.12 bash scripts/run_b0_pilot.sh
```

## Vision 비교군

B0 환경과 ImageNet-100 manifest를 준비한 뒤 동일 학습기에서 비교군을 선택한다. `--variant`가 공통 B0 YAML에 적용하는 고정 구조는 `training/config.py`에 있다. 실행 시 적용된 전체 설정은 `run.json`에 기록한다.

```bash
.venv/bin/python -m training.vision --variant a1 --pilot-steps 100
```

지원 구조는 B0, A1, F1, F2, R1, R2, G0이다. mHC와 PolyNorm은 Motif의 [고정 소스](https://github.com/MotifTechnologies/motif3-training-example/tree/f2cad4115bde073bc61dead4dce8db9711db0ab6)를 참고한 PyTorch 연산을 사용한다. A1은 [Differential V2](https://huggingface.co/blog/microsoft/diff-attn-v2)의 동일 K/V head pairing을 두 번의 SDPA로 계산한다. CUDA 비용은 각 구조에서 실측한다.
