# Mini-Motif-VL 최종 코드와 데이터

이 저장소에는 처음부터 학습한 Mini-Motif-VL의 Vision·Language·멀티모달 실험과, 수능·모의평가 문항에 네 모델을 적응시킨 실험이 함께 있다. 발표용 채팅은 정답과 풀이를 함께 학습한 Qwen3-VL-2B-Instruct의 74회 LoRA를 사용한다.

## 기출 성능표

| 질문 | 분할과 조건 | 결과 |
|---|---|---|
| 기출 학습 전과 정답·풀이 학습 후의 차이는? | 2025학년도 Val, 같은 두 줄 지시, 업데이트 0회와 선정 시점 | [과목별 분자·분모·정답률, 4모델 8행](../results/csat-rationale-20261207/baseline-and-selected-val.csv) |
| 정답만 학습한 경우와 풀이까지 학습한 경우의 차이는? | 2025학년도 Val, 두 어댑터에 같은 두 줄 지시 | [Val 대조표](../results/csat-rationale-20261207/paired-val.csv) |
| 두 학습 조건이 다음 학년도에 얼마나 일반화했나? | 2026학년도 Test, 두 줄 지시 | [Test 결과의 answer_only_same_prompt 및 answer_and_rationale 행](../results/csat-rationale-20261207/all-models.csv) |
| 답만 요청했을 때 기출 LoRA 전후의 차이는? | 2026학년도 Test, 한 줄 지시 | [학습 전후 과목별 정답률·득점률](../results/csat-qwen-20261204/comparison/comparison.csv) |

Qwen 정답·풀이 모델은 Val 87/390(세 과목 평균 24.66%), Test 78/390(23.22%)을 기록했다. 과목 평균은 국어 168문항, 수학 138문항, 영어 독해 84문항의 정답률을 같은 비중으로 평균한 값이다. 정답 번호는 공식 인정 답 기준이고 풀이 문장 자체에 대한 교사 전수 검수는 수행하지 않았다.

## 기출 1,950문항과 이미지

[제출용 데이터셋 폴더](https://drive.google.com/drive/folders/1DkXKO7w__DNicSrjvbfe44ZZijfEfo43)에서 두 버전을 모두 받을 수 있다. 폴더 안의 **01. 기출 데이터셋 — 정답 전용**에는 한 줄 정답 실험 자료가, **02. 기출 데이터셋 — 정답 + 풀이**에는 한국어 풀이 생성 실험 자료가 들어 있다.

- [GitHub 기출 라벨과 구축 코드](../data/releases/csat-labels-and-build.zip)에 정답 전용 및 정답·풀이 두 배포본의 Train·Val·Test JSONL, 지시문, 공식 답·배점, 모델 작성 풀이, 분할·검수 자료와 원본 패키지의 준비 코드를 담았다. 두 판의 상대경로는 각각 `answer-only/`, `answer-and-rationale/` 아래에 보존했다.
- 2022~2024학년도 Train 1,170문항, 2025학년도 Val 390문항, 2026학년도 Test 390문항이다. 두 판의 문항 ID·분할·이미지 경로·해시 및 인정 답을 대조했고, 정답 전용 원본의 고유 이미지 2,114장을 파일 단위로 검증했다. [15개 시험 회차와 원 출처](../data/manifests/csat_sessions.csv)
- **정답 전용 원본**은 두 조각을 함께 받아 결합한다. [ZIP .001](https://drive.google.com/file/d/1eEnLSbBsDHUPk-V3laDLMz0d6T40aWRO/view) · [ZIP .002](https://drive.google.com/file/d/13bCLQc2u0YfuylvEVwKBQRUu4K411jJK/view) · [복원·검증 명령](csat-domain-adaptation.md)
- **정답·풀이 원본**은 두 ZIP을 같은 디렉터리에 푼다. 이미 정답 전용 원본 이미지를 복원했다면 같은 이미지 파일을 사용한다. 학습 시 검증하는 공동학습 ZIP의 SHA-256은 `18373df2e8368504563a0a3199e62ba7e7d385482365538028af789cd09a4b03`이다. [세 분할 JSONL·Train 이미지](https://drive.google.com/file/d/1Ea4kWFFfi4tM56bvPNfFRqzj4dXyTPeg/view) · [Val·Test 이미지](https://drive.google.com/file/d/1QrBetVUuu8P_JrBZPZq8W3NB2wSsvBli/view)

## 모델과 발표 데모

| 파일 | 내용 |
|---|---|
| [Qwen 데모 어댑터](../demo/weights/qwen-exam-74.pt) | 정답·풀이 학습 74회. Flask가 저장소에서 직접 로드하고 선정 보고서의 SHA-256과 대조한다. |
| [정답 전용 어댑터](../results/raw/answer-only-adapters.zip) | C4, SmolVLM, VARCO, Qwen의 Val 선정 가중치 |
| [나머지 정답·풀이 어댑터](../results/raw/answer-and-rationale-adapters.zip) | C4, SmolVLM, VARCO의 Val 선정 가중치. Qwen은 위 데모 파일을 사용한다. |
| [토크나이저 파일](../data/releases/trained-tokenizers.zip) | 실제 학습한 BPE32, SuperBPE32, SuperBPE64와 레시피 |

실험 노트북에서는 저장소 루트에서 다음 명령을 실행한다. 첫 요청에 모델을 로드하며 문항 이미지와 질문을 보내면 정답과 한국어 풀이가 스트리밍된다.

```bash
bash scripts/run_live_demo.sh
```

새 GPU 환경에서는 Python 3.12와 실험 환경의 PyTorch CUDA 조합을 설치하고 다음과 같이 실행할 수 있다. 데모는 기본 모델의 고정 리비전을 로컬 캐시에서 읽으므로 최초 1회 이를 준비한다. 새 환경에서의 전체 재설치는 검증 범위에 포함하지 않았다.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install Flask==3.1.2 transformers==4.57.3 huggingface-hub==0.36.2 tokenizers==0.22.2 Pillow==13.0.0 PyYAML==6.0.3 numpy==2.5.4
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-2B-Instruct', revision='89644892e4d85e24eaac8bacfd4f463576704203')"
HF_HUB_OFFLINE=1 python -m demo.live --port 5057
```

브라우저에서 `http://127.0.0.1:5057/`을 연다. 같은 Wi-Fi의 다른 기기에서 시연하려면 실행 시 `--host <노트북의 Wi-Fi IPv4>`를 지정한다. [데모 구현](../demo/live.py) · [어댑터 선정·해시](../results/csat-rationale-20261207/report.json) · [기본 모델 고정 리비전](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)

## 학습·평가 원자료와 재현

| 자료 | GitHub 파일 |
|---|---|
| 기출 문항별 예측·채점·모델 선정 기록 | [원시 결과 ZIP](../results/raw/csat-predictions.zip). 내부 경로에 실험명과 Val 또는 Test가 표시된다. |
| Vision·언어·VLM 단계별 학습 로그 | [Vision](../results/raw/vision-training-metrics.zip) · [200M 언어 사전학습](../results/raw/language-training-metrics.zip) · [멀티모달 학습](../results/raw/vlm-training-metrics.zip) |
| 내부 시험 및 공개 벤치마크 | [비전·언어·VLM 결과표와 그림](../results/final-report/) · [14개 SQLite 원본 및 평가 요약](../results/final-evaluation/) |
| 하드웨어 분석 | [실측 GPU 카운터 CSV](../results/raw/roofline-counters.zip) · [분석 결과](../results/analysis-followup-20261202/) |
| 업스트림 데이터 재구성 | [분할 인덱스·출처·리비전·해시](../data/releases/upstream-split-indices.zip) · [언어 데이터](../data/) · [실험 설정](../configs/) |
| 학습 상태와 체크포인트 위치 | [실행 명령·환경·한계](../EXPERIMENT_STATUS.md) · [로컬 주요 실험의 체크포인트 파일 목록과 크기](../results/raw/checkpoint-inventory.csv) |
| 측정 당시 실행 보조 코드 | [기출 대조 평가, 하드웨어 계측, 브라우저 및 제출 자료 검증 스크립트](../results/raw/research-run-scripts.zip). ZIP 안의 경로는 실험 디렉터리 기준이다. |
| 별도 작업 디렉터리의 이전 작업본 | [초기 데이터 준비 코드와 Pilot 시점 CSV](../results/raw/worktree-history.zip). 최종 학습 구현은 저장소의 data·training 패키지에 있다. |

ImageNet·FineWeb·멀티모달 원천은 고정한 원 배포본에서 준비한다. 중간 옵티마이저·대형 가중치는 실험 볼륨에 보존한다. 주요 실험의 체크포인트 인벤토리에는 481개 경로가 있으며 경로별 파일 크기의 합은 약 254 GB다. 새로 묶은 파일과 평가 DB는 저장소 루트에서 아래 명령으로 확인한다.

```bash
sha256sum -c docs/final-artifacts.sha256
```
