<div align="center">

# ![Mini-Motif-VL — C4 시각 인코더와 MoE 디코더, 이미지 패치 196개에서 시각 토큰 49개로](docs/figures/mini-motif-vl-banner.jpg "이미지 패치를 2×2씩 묶어 한국어·영어 텍스트와 함께 처리하는 Mini-Motif-VL")

**소형 시각언어모델 구축과 수능·모의평가 문항 파인튜닝**

[DoMaBaem](https://github.com/DoMaBaem) &nbsp;·&nbsp; 한성대학교 시각지능학습 &nbsp;·&nbsp; 2026

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](docs/training.md)
[![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](scripts/run_b0_pilot.sh)
[![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-568500?style=flat-square&logo=nvidia&logoColor=white)](scripts/run_b0_pilot.sh)
[![Transformers 4.57.3](https://img.shields.io/badge/Transformers-4.57.3-A96A00?style=flat-square&logo=huggingface&logoColor=white)](results/csat-rationale-20261207/report.json)
[![Flask 3.1.2](https://img.shields.io/badge/Flask-3.1.2-13786F?style=flat-square&logo=flask&logoColor=white)](demo/live.py)

[**연구보고서**](https://docs.google.com/document/d/1Pz29BPBFuvi40DFzrqL5UWG7N59czNQ2zUftlitu32E/edit) &nbsp; / &nbsp; [**기출 데이터셋**](https://drive.google.com/drive/folders/1DkXKO7w__DNicSrjvbfe44ZZijfEfo43) &nbsp; / &nbsp; [**실험 결과**](results/final-report/) &nbsp; / &nbsp; [**학습 가이드**](docs/training.md) &nbsp; / &nbsp; [**웹 데모**](#웹-데모)

</div>

**이미지를 더 잘 분류하는 인코더로 시험지의 작은 글자까지 읽을 수 있을까?** Motif-3의 설계를 참고해 약 1억 8천만 파라미터의 한국어·영어 시각언어모델을 처음부터 학습했다. 이어 수능·모의평가 1,950문항을 이미지 문답 데이터로 구성하고, 자체 모델과 공개 모델 3종에 정답과 풀이를 함께 학습시켰다.

[![왼쪽은 인코더 13종의 ImageNet-100 검증 정확도와 배치 지연, 오른쪽은 네 모델의 기출 학습 전후 2025학년도 검증 과목 평균이다.](docs/figures/validation.svg)](docs/figures/validation.svg)

**그림 1. 두 실험의 검증 결과.** 왼쪽에서 C4는 검증 정확도가 가장 높았고, C1은 C4의 절반 수준의 지연으로 37.14%를 기록했다. 오른쪽에서 기출 학습 후 점수가 가장 높은 모델은 Qwen3-VL, 향상 폭이 가장 큰 모델은 VARCO였다. [인코더 측정값](results/analysis-followup-20261202/vision-costs.csv) · [기출 검증 결과](results/csat-rationale-20261207/baseline-and-selected-val.csv)

## 1. Mini-Motif-VL 구축

### 모델 구조

C4 인코더는 224 × 224 이미지를 196개 패치로 처리한다. 연결부에서 이웃한 2 × 2 패치를 묶으면 시각 토큰 49개가 된다. 디코더는 이 토큰을 질문의 텍스트 임베딩 사이에 넣고 다음 토큰을 예측한다.

<p align="center">
  <a href="docs/figures/mini-motif-vl.png"><img src="docs/figures/mini-motif-vl.png" width="49%" alt="이미지와 텍스트의 결합, GDLA 및 MoE 디코더 구조"></a>
  <a href="docs/figures/c4.png"><img src="docs/figures/c4.png" width="49%" alt="C4 시각 인코더의 차분 어텐션, Gated PolyNorm과 네 갈래 잔차 경로"></a>
</p>

<p align="center"><b>그림 2.</b> <a href="docs/figures/mini-motif-vl.png">전체 모델과 언어 디코더</a> &nbsp;·&nbsp; <a href="docs/figures/c4.png">C4 시각 인코더 상세 구조</a></p>

| 구성 요소 | 구현 |
|---|---|
| [시각 인코더](models/vision.py) | 8층, 너비 384. 7 × 7 지역 어텐션 3층과 전역 어텐션 1층을 두 번 반복 |
| [연결부](models/vlm.py) | 패치 4개를 이어 붙인 뒤 두 선형층과 GELU로 1,536차원을 768차원으로 투영 |
| [언어 디코더](models/decoder.py) | 12층, 너비 768. GDLA 어텐션과 Modified mHC 사용. 첫 층은 Dense, 이후 11개 층은 MoE |
| [전문가 라우팅](training/routing.py) | 각 MoE 층에서 토큰마다 전문가 8개 중 2개를 선택하고 공유 전문가 1개를 함께 사용 |
| [토크나이저](tokenizer/) | SuperBPE 어휘 32,768개. 이미지와 텍스트를 합쳐 최대 512토큰 |

### 인코더 선정과 연산 비용

ImageNet-100의 같은 학습 이미지 30,000장으로 후보 12종과 DeiT-S/16을 각각 10에포크 학습했다. 기준 모델 B0의 어텐션, FFN, 잔차 연결을 하나씩 바꾼 뒤 조합했다. **C4는 Differential Attention V2, Gated PolyNorm, mHC를 함께 적용한 구성**이다.

| 인코더 | 검증 Top-1 ↑ | 시험 Top-1 ↑ | 배치 지연 ↓ | 학습 시간 ↓ |
|---|---:|---:|---:|---:|
| DeiT-S/16 | 30.20% | 27.92% | **6.47 ms** | **0.217 h** |
| B0 | 33.14% | 30.36% | 9.04 ms | 0.267 h |
| **C4** | **38.10%** | **35.30%** | 32.54 ms | 0.952 h |

검증과 시험은 각각 5,000장이다. 지연은 RTX 5070 Laptop GPU에서 이미지 16장을 BF16으로 분류하는 순전파 시간의 중앙값이다. C4는 B0보다 시험 정확도가 **4.94%p** 높았고, 배치 지연은 **3.60배**였다. 단일 시드(42)에서 측정한 결과다.

캡션 500건으로 연결부를 검증했을 때 교차 엔트로피(CE)는 C4 **4.7870**, G\* 4.7922, B0 4.7983이었다. 이 결과로 C4를 선정한 뒤 멀티모달 학습을 이어갔다. [후보 선정 기록](results/vision-full-20261128/selection-finalists.json) · [분류 시험](results/final-report/vision-test.csv) · [캡션 정렬](results/final-report/alignment.csv) · [GPU 비용 분석](results/analysis-followup-20261202/)

### 언어 사전학습과 멀티모달 후학습

한국어 1억 4천만 개와 영어 6천만 개의 다음 토큰을 예측하도록 디코더를 학습했다. 이후 캡션 정렬 2만 건, 공동 학습 1만 건, 지시 학습 1만 건을 거쳤다. 마지막 단계에서는 동일한 체크포인트에서 출발해 같은 문답 2,000건을 같은 순서로 125회 업데이트했다.

| 후학습 방식 | 학습 파라미터 | 최대 GPU 할당 메모리 ↓ | 내부 시험 CE ↓ |
|---|---:|---:|---:|
| Full SFT | 179,585,128 | 3.444 GiB | **3.7072** |
| LoRA SFT | 466,944 | **0.963 GiB** | 3.7110 |

LoRA는 최대 할당 메모리를 **72.0%** 줄였다. 내부 시험 CE 차이는 0.0038이었다. [언어 학습 곡선](results/language-loss-200m/loss.png) · [학습 단계별 측정값](results/final-report/post-training.csv) · [LoRA 구현](models/lora.py)

### 분류에서 문서 이해로

| 모델 | TextVQA · VQA 합의 점수 ↑ | DocVQA · ANLS ↑ | K-MMBench · CircularEval ↑ |
|---|---:|---:|---:|
| Mini-Motif-VL C4 · Full SFT | 6.33% | 2.76% | **1.46%** |
| Mini-Motif-VL C4 · LoRA SFT | 6.30% | 2.73% | 1.37% |
| SmolVLM-256M | **51.07%** | **55.05%** | 0.34% |

TextVQA와 DocVQA는 검증 문항 각 1,000개, K-MMBench는 개발 세트 원문항 1,164개로 평가했다. K-MMBench에서 모든 선택지 순환본을 맞힌 원문항은 C4 Full SFT가 17개, SmolVLM이 4개였다. C4는 전체 응답 4,329개 중 3,945개에서 선택지 번호를 추출할 수 없었다. [벤치마크별 점수와 실패 건수](results/final-report/visual-benchmarks.csv)

> **모델은 이미지에 따라 답을 바꿨을까?** 정답만 학습한 C4에 기출 검증 세트의 객관식 351문항을 주고, 1~5 중 하나를 고르게 했다. 같은 과목의 다른 이미지로 바꿔도 **325문항에서 같은 번호**를 선택했다. 정답은 원본 67개, 교체 후 65개였다. 후속 과제는 같은 지문을 텍스트와 이미지로 각각 제시해 문자 판독과 언어 이해가 결과에 미치는 영향을 구분하는 것이다. [이미지 교체 진단](results/csat-20261202/choice-diagnostic-val.json)

## 2. 수능·모의평가 문항 특화

### 데이터셋

한국교육과정평가원의 6월·9월 모의평가와 수능 15회분에서 국어와 수학의 공통·선택 문항, 영어 독해 18~45번을 수집했다. 각 문항에 공통 지문과 문제 이미지, 공식 인정 답안, 배점을 연결했다. 학년도와 공통 지문을 기준으로 분할했고, 분할 간 동일한 이미지 해시는 0건이었다.

| 분할 | 학년도 | 국어 | 수학 | 영어 독해 | 합계 |
|---|---|---:|---:|---:|---:|
| Train | 2022–2024 | 504 | 414 | 252 | **1,170** |
| Val | 2025 | 168 | 138 | 84 | **390** |
| Test | 2026 | 168 | 138 | 84 | **390** |

같은 문항 ID에 **정답 전용**과 **정답 + 한국어 풀이** 두 가지 학습 표적을 제공한다. 풀이는 모델이 생성했으며, 공식 답과의 일치 여부와 필드 누락을 검사했다. 풀이 과정의 논리적 정확성은 별도 검증이 필요하다.

[이미지 포함 데이터셋](https://drive.google.com/drive/folders/1DkXKO7w__DNicSrjvbfe44ZZijfEfo43) · [라벨과 구축 코드](data/releases/csat-labels-and-build.zip) · [회차별 출처](data/manifests/csat_sessions.csv) · [복원과 검증](docs/final-delivery.md)

### 검증 세트에서 모델 선정

네 모델의 기존 가중치를 고정하고 디코더 어텐션에 랭크 8의 LoRA를 적용했다. 학습 전후 모두 첫 줄에 정답, 다음 줄에 풀이를 요청했다. 선정 기준은 국어·수학·영어 독해 정답률의 산술평균이다.

| 모델 | 학습 전 Val | 정답 + 풀이 Val | 선정 업데이트 | 학습 후 정답 수 |
|---|---:|---:|---:|---:|
| Mini-Motif-VL C4 | 0.00% | 0.00% | 74 | 0/390 |
| SmolVLM-256M-Instruct | 0.72% | 0.72% | 56 | 3/390 |
| VARCO-VISION-2.0-1.7B | 5.29% | 13.95% | 74 | 53/390 |
| **Qwen3-VL-2B-Instruct** | 22.39% | **24.66%** | **74** | **87/390** |

### 다음 학년도 시험과 풀이 제거 실험

정답과 풀이를 함께 학습한 네 후보 중 검증 점수가 가장 높은 **Qwen3-VL-2B-Instruct의 74회 체크포인트**를 웹 데모에 사용했다. 2026학년도 시험 결과는 다음과 같다.

| 국어 | 수학 | 영어 독해 | 과목 평균 | 전체 정답 수 |
|---:|---:|---:|---:|---:|
| 16.67% (28/168) | 10.14% (14/138) | 42.86% (36/84) | **23.22%** | **78/390 (20.00%)** |

풀이를 학습에서 제외한 어댑터에도 같은 두 줄 지시와 최대 320토큰을 적용했다. 정답만 학습했을 때와 풀이를 함께 학습했을 때 VARCO는 각각 **25개와 49개**, Qwen은 **80개와 78개**를 맞혔다. 풀이 학습의 효과는 모델에 따라 달랐다. 두 조건은 같은 2026학년도 시험 문항을 재사용했으며, 점수는 첫 줄의 정답을 기준으로 계산했다. [과목별 검증 결과](results/csat-rationale-20261207/baseline-and-selected-val.csv) · [동일 지시문 시험 결과](results/csat-rationale-20261207/all-models.csv)

## 웹 데모

<p align="center">
  <a href="demo/live.py"><img width="560" src="docs/figures/exam-chat.png" alt="문제 이미지와 질문을 입력하는 기출 문답 웹 데모의 첫 화면"></a>
</p>

문제 이미지 한 장을 첨부하고 질문하면 Flask 서버가 로컬 GPU에서 **Qwen3-VL-2B-Instruct + 기출 LoRA**로 정답과 풀이를 생성한다. 같은 이미지에 대해 이어서 질문할 수 있다.

실제 시연에서 모델은 수학 1번의 정답 ②를 맞혔지만 식을 잘못 읽었다. 정답이 맞아도 풀이의 각 단계는 확인해야 한다. [시연 기록](EXPERIMENT_STATUS.md) · [선정 어댑터](demo/weights/qwen-exam-74.pt)

### 실행 방법

```bash
git clone https://github.com/DoMaBaem/Mini-Motif-VL.git
cd Mini-Motif-VL
```

1. Python 3.12와 CUDA GPU 환경에서 [설치 안내](docs/final-delivery.md#모델과-발표-데모)에 따라 의존성과 고정 버전의 Qwen 기본 모델을 준비한다. 기출 LoRA 가중치는 저장소에 포함되어 있다.
2. 해당 환경에서 아래 명령을 실행하고 [로컬 데모](http://127.0.0.1:5057/)를 연다. 첫 요청에서 모델을 로드한다.

```bash
HF_HUB_OFFLINE=1 python -m demo.live --port 5057
```

## 재현과 참고 자료

| 목적 | 자료 |
|---|---|
| B0 파일럿부터 멀티모달 후학습까지 실행 | [학습 가이드](docs/training.md) · [공통 설정](configs/) · [학습 코드](training/) |
| 기출 LoRA 학습과 채점 재현 | [기출 실험 가이드](docs/csat-domain-adaptation.md) · [풀이 학습 코드](training/exam_rationale.py) · [평가 코드](evaluation/) |
| 결과 검증과 오류 분석 | [원시 로그와 체크섬](docs/final-delivery.md) · [실험 기록](EXPERIMENT_STATUS.md) · [단계별 결과표](results/final-report/) |
| 모델 설계와 구현 대조 | [설계 명세](PROJECT_CONTEXT.md) · [Motif-3 기술보고서](https://arxiv.org/abs/2608.09119) · [Motif 공식 구현](https://github.com/MotifTechnologies/motif3-training-example/tree/f2cad4115bde073bc61dead4dce8db9711db0ab6) · [Differential Transformer V2](https://huggingface.co/blog/microsoft/diff-attn-v2) |
