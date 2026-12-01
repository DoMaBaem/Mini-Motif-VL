# Mini-Motif-VL 분석 보완 요청 — 실험 담당 Codex 전달용

- 작성 기준: 2026-12-02, 한국 시간
- 업로드 직전 최신 확인: EXPERIMENT_STATUS.md의 2026-12-02 C4 표현·커널 추가 측정 기록과 Google Docs 최신 결과 절 반영
- 프로젝트: [DoMaBaem/Mini-Motif-VL](https://github.com/DoMaBaem/Mini-Motif-VL)
- 연구 문서: [Mini-Motif-VL 연구계획서](https://docs.google.com/document/d/1Pz29BPBFuvi40DFzrqL5UWG7N59czNQ2zUftlitu32E/edit?tab=t.0)
- 목적: 이전에 계획한 분석 가운데 빠진 후처리·그림·비교표·해석을 완성하고, 실제로 측정하지 못한 항목은 상태를 정확히 기록
- 경로 기준: 아래 파일 경로는 별도 표기가 없으면 저장소 루트 기준

> 이 파일을 작업 요청으로 읽고, 최신 저장소 상태와 원시 결과를 확인한 뒤 남은 보완을 수행해 줘. 초기 감사 이후 완료된 항목을 아래에 갱신했다. 이미 반영된 그림·표는 재생성하거나 중복 삽입하지 말고, 남은 시점별 rank·entropy 및 FFN 가중치 분석을 우선한다. 지식 증류는 사용자가 의도적으로 제외·변경한 항목이다.

### 업로드 직전 확인된 변경 사항

- Vision loss·Tokens@Loss 그림, 최종 Hybrid/Global·GPU 표, Alignment 3후보, 고정 입력 VLM 추론 비용, Tokenizer 처리량은 현재 구글 문서에 반영 완료.
- 최종 시점의 rank·attention entropy·loss landscape 그림도 반영 완료. 학습 중 6시점을 연결한 변화 그림과 SwiGLU–PolyNorm gate/up/down 가중치 분석은 별도 보완 대상.
- C4 최종 표현 진단도 추가 완료. 기존 대표 5종의 6시점 진단과 구분해 재사용.
- CUPTI 13.2의 개별 GPU kernel 시간 추적은 완료. 남은 Roofline 문제는 DRAM 카운터 접근 권한 부족이며, 모든 kernel 측정이 실패한 상태가 아님.
- 근거: [최신 상태 기록](EXPERIMENT_STATUS.md), [C4 표현 결과](results/vision-full-20261128/diagnostics/c4-final/summary.json), [커널 추적](results/final-evaluation/kernel-activity.json), [카운터 접근 진단](results/final-evaluation/roofline-counter-access.json).

## 1. 먼저 유지해야 할 결정

| 항목 | 적용할 결정 |
| --- | --- |
| 지식 증류 / KD / MOPD | 현재 필수 실험에서 제외. 누락 실험으로 복구하지 말 것. 현재 Post-training 비교는 Full SFT와 LoRA SFT |
| 아키텍처·학습 예산 | 기존 설정 유지. 이번 요청을 이유로 모델 재학습, 새로운 구조 조합, 학습량 확대를 추가하지 않음 |
| Seed | 기존 Seed 42 유지. 다중 seed는 이번 보완 범위에 추가하지 않음 |
| Vision GDA | 의도적으로 제외된 후보. 다시 추가하지 않음 |
| 자체 도매 주문 데이터 | 필수 누락 항목으로 취급하지 않음 |
| Tokenizer 비교 | 기존 압축·처리량·복원성 분석을 보완. Tokenizer 4종별 LLM/VLM 전체 재학습을 추가하지 않음 |
| 표현 진단 대표군 | B0 / A1 / F2 / R1 / R2의 6시점 진단 유지. C4는 최종 시점 추가 진단 완료이므로 기존 결과를 재사용하고, C4의 6시점 진단을 새 필수 실험으로 추가하지 않음 |
| 공통 Decoder의 200M | 모델 파라미터 수가 아니라 사전학습 target token 예산을 가리킴 |
| 새 과제 | 수능·모의고사 데이터 확장 등 별도 논의는 이번 누락 보완과 분리 |

### 실행 전 확인

1. 현재 브랜치·HEAD, 작업 트리 변경 사항, EXPERIMENT_STATUS.md를 확인한다.
2. 아래 결과 파일이 최신 기록과 일치하는지 확인한다. 이 전달문은 작성 시점의 감사 결과이므로 이후 완료된 작업은 중복 실행하지 않는다.
3. 경로가 바뀌었거나 파일이 없으면 rg / rg --files로 저장소와 기존 실행 디렉터리를 먼저 찾는다.
4. 원시 CSV/JSON, 체크포인트, 데이터 분할, seed, 지표 정의는 보존한다.
5. 원본에 없는 값을 추정해 빈칸을 채우지 않는다. 필요한 자료가 실제로 없으면 해당 항목만 구체적으로 보고한다.

## 2. 작업 요약 — 최신 상태 기준

| ID | 항목 | 업로드 직전 상태 | 이번에 필요한 작업 |
| --- | --- | --- | --- |
| A1 | 학습 진행에 따른 rank·entropy | 대표 5종 × 6시점 측정 완료. 최종 층별 그림 및 C4 최종 수치 반영 완료 | 남은 시점별 변화 그림 생성·해석 |
| A2 | SwiGLU–PolyNorm FFN 가중치 분석 | gate/up/down rank·entropy 측정 완료. 전용 비교 그림·해석 미반영 | 기존 CSV로 표·그림·해석 작성 |
| A3 | Loss landscape | 6시점 그림 존재. 최종 비교 그림은 문서 반영 완료 | 기존 최종 그림 유지, 학습 시점별 변화 비교 보완 |
| A4 | Vision loss·token efficiency | 그림 6·7 및 C4 수치 반영 완료 | 원본·캡션 확인만. 재학습·중복 삽입 금지 |
| A5 | 최종 Hybrid/Global·GPU 비교 | C4/G* 비교 및 최종 GPU 행 반영 완료 | 측정 단계·메모리 범위의 일관성 확인 |
| A6 | Alignment 선정 근거 | B0/C4/G* 비교표 반영 완료 | 기존 표 유지·원본 대조 |
| A7 | VLM 추론 비용 | 5모델의 고정 입력 시간·전처리·생성속도·VRAM 표 반영 완료 | 입력 규모·생성 길이·측정 범위 주석 확인 |
| A8 | Tokenizer 처리량 | 4종 × KO/EN 8행 tokens/s 반영 완료 | 단위·actual vocab·비교 해석 확인 |
| A9 | 방법·결과 일치 | 2시점 설명과 6시점 범위, 기본 GPU 비용의 Pilot/본학습 설명 일부 혼재 | 실제 분석 범위와 측정 조건을 일치시킴 |
| B1 | Roofline | Kernel 추적·시간 그림 완료. DRAM/AI만 권한 문제로 N/A | 기존 커널 자료 재사용, 카운터 제한 정확히 기록 |

**우선순위:** A1·A2, A3의 시점별 비교, A9를 먼저 수행한다. A4–A8은 완료된 결과의 검증 대상으로 유지한다. B1은 이미 있는 커널 측정을 되풀이하지 않으며 DRAM 접근 제한 때문에 나머지 작업을 보류하지 않는다.

## 3. A1 — 학습 시점별 Rank·Entropy

### 입력 자료

~~~
results/vision-full-20261128/diagnostics/representations/weights.csv
results/vision-full-20261128/diagnostics/representations/hidden.csv
results/vision-full-20261128/diagnostics/representations/attention.csv
results/vision-full-20261128/diagnostics/representations/provenance.json
analysis/representation_figures.py
~~~

### 확인된 범위

| 항목 | 범위 |
| --- | --- |
| 모델 | B0 / A1 / F2 / R1 / R2 |
| Step | 0 / 1,875 / 4,688 / 9,375 / 14,063 / 18,750 |
| 대응 진행률 | 약 0 / 10 / 25 / 50 / 75 / 100% |
| 층 | 1–8층 |
| 평가 입력 | 동일한 고정 VAL 256장 |
| 가중치 CSV | 1,968행 |
| Hidden CSV | 240행 |
| Attention CSV | 336행 |

기존 representation_figures.py에는 마지막 step만 사용하는 분기가 있다. 기존 spectra.png / attention.png는 구글 문서에 반영됐지만 학습 중 변화를 보여주지는 못한다. C4의 최종 진단은 results/vision-full-20261128/diagnostics/c4-final/summary.json에 별도로 있으며, C4에 중간 시점 자료가 있는 것으로 간주하지 않는다.

### 요청

- x축을 step 또는 학습 진행률로 한 rank·entropy 변화 그래프를 만든다.
- Weight stable rank, hidden stable rank, hidden normalized spectral entropy를 구분한다.
- Attention은 B0와 A1의 signal/noise 등을 구분해 학습 중 변화를 정리한다.
- 기존 최종 시점의 층별 그림도 활용한다. 모든 모델·층·지표를 한 그래프에 몰아넣지 말고 소수의 패널로 구성한다.
- Q/K/V/O가 모두 저장돼 있으므로 Q 하나만 보여주는 현재 표를 보완한다. 행렬 모양이나 정의가 다른 대상은 구분해 표시한다.
- 층 평균을 제시하면 집계 규칙을 적고, 원래 층별 값도 추적 가능하게 둔다.

### 해석·완료 기준

- Stable rank, energy effective rank, spectral entropy를 서로 다른 지표로 표기.
- 지표 정의·정규화·N/A 처리는 기존 코드와 문서의 정의 유지.
- Signed differential map에 Shannon entropy를 직접 적용하지 않음. Signal/noise의 확률 분포와 절댓값 정규화 기반 보조 지표를 구분.
- 기존 CSV만으로 그림 생성; 재학습이나 새로운 forward 진단 불필요.
- 그림마다 모델, 층/집계, 시점, 샘플 수, 원본 경로가 확인 가능.
- 동일 seed·설정의 관측값이라는 범위에서 해석.

## 4. A2 — SwiGLU와 Gated PolyNorm의 FFN 가중치 분석

### 목적과 입력

- B0의 SwiGLU와 F2의 Gated PolyNorm을 비교한다.
- weights.csv의 ffn.gate / ffn.up / ffn.down을 사용한다.
- 현재 spectra.png는 Q rank·hidden 지표 중심이므로 FFN 전용 비교가 필요하다.

### 요청

- W_gate / W_up / W_down의 stable rank와 spectral entropy를 비교한다.
- 학습 시점별 변화와 최종 층별 차이를 함께 보여준다.
- 표·그림은 기존 원시값에서 생성하고, 숫자를 수동으로 전사하지 않는 재현 가능한 후처리로 만든다.

### 원본 대조용 값

아래는 최종 18,750 step, 8층의 stable rank다. 실행 시 원본과 대조한다.

| 가중치 | B0: SwiGLU | F2: Gated PolyNorm |
| --- | ---: | ---: |
| W_gate | 22.5304 | 44.7252 |
| W_up | 7.9674 | 9.2081 |
| W_down | 12.7584 | 17.0257 |

- 이 차이를 가중치 스펙트럼의 관측 차이로 기술한다.
- Rank가 크다는 사실만으로 성능 우월성, 표현 붕괴 방지, 인과관계가 입증됐다고 쓰지 않는다.
- Hidden 지표와 validation 성능을 함께 해석한다.
- GELU에 존재하지 않는 gate 행렬을 억지로 비교하지 않는다.

## 5. A3 — 기존 Loss Landscape와 시점별 변화

### 기존 자료

최종 B0/R1/R2 비교는 현재 문서의 그림 10에 반영 완료됐다. 다음 여섯 디렉터리에 landscape.png가 있고 B0/R1/R2의 원시 자료도 있다.

~~~
results/vision-full-20261128/diagnostics/landscape-000pct/
results/vision-full-20261128/diagnostics/landscape-010pct/
results/vision-full-20261128/diagnostics/landscape-025pct/
results/vision-full-20261128/diagnostics/landscape-050pct/
results/vision-full-20261128/diagnostics/landscape-075pct/
results/vision-full-20261128/diagnostics/landscape-100pct/
~~~

### 요청

- 이미 삽입된 최종 그림은 유지하고, 기존 여섯 시점 그림으로 학습 중 변화가 보이는 비교 패널을 보완한다. 필요하면 기존 surface 자료로 배치·색상·레이블만 정리한다.
- 최종 B0/R1/R2 비교와 학습 시점별 변화가 보이도록 구성한다.
- 기존 조건인 고정 VAL16, 필터별 정규화 방향, ±0.1 범위, 21×21 격자를 캡션에 명시한다.
- 비교 패널의 좌표 범위와 색축 정책을 명확히 한다.
- 중심점 CE 표만으로 landscape 분석을 대체하지 않는다.
- 전체 solution space를 측정한 것으로 표현하지 말고, **선택한 방향에 따른 체크포인트 주변의 2차원 loss 단면**이라고 설명한다.
- 서로 다른 모델의 중심 loss나 표면 모양 하나만으로 일반화 우월성을 단정하지 않는다.

## 6. A4 — Training Loss와 Token Efficiency 검증

### 입력 자료

~~~
results/vision-full-20261128/curves/all-ce.png
results/vision-full-20261128/curves/individual-ce.png
results/vision-full-20261128/curves/all-summary.csv
results/language-loss-200m/loss.png
results/language-loss-200m/interval-ce.csv
results/language-loss-200m/manifest.json
results/language-validation-200m.csv
~~~

### 요청

현재 문서 §3.2의 그림 6·7 및 C4 결과 행은 반영 완료 상태다. 아래는 검증 기준이며 같은 그림·표를 다시 삽입하라는 요청이 아니다.

- 기존 Vision Train/VAL 곡선과 원본 로그의 대응을 확인한다.
- 전체 후보 그림이 과밀하면 개별 요소 비교와 최종 후보 비교로 패널을 나눈다.
- x축의 누적 토큰은 Vision patch tokens임을 명시한다. Decoder target tokens와 같은 양으로 섞지 않는다.
- 원시값·평활값을 구분하고 smoothing 방법을 캡션에 적는다.
- 최종 후보의 Train/VAL CE, Tokens@Loss, B0 대비 절감률을 원본과 대조한다. 실제로 공란이 남아 있는 항목만 기존 CSV로 보완한다.
- 기존 목표 CE 4.50 / 4.00과 연속 2회 도달 판정 규칙을 유지한다. 결과를 보고 임계값을 다시 고르지 않는다.
- Decoder VAL 곡선은 이미 문서에 있다. 필요하면 기존 200M Train+VAL 자료로 보완하되, Decoder 분석 전체가 누락됐다고 쓰지 않는다.

### 원본 대조용 값

| 후보 | VAL CE | VAL Top-1 | Tokens@4.50 | Tokens@4.00 |
| --- | ---: | ---: | ---: | ---: |
| B0 | 2.763667 | 33.14% | 2,941,568 | 8,821,568 |
| C4: 최종 Hybrid | 2.507414 | 38.10% | 2,941,568 | 5,880,000 |
| G*: 최종 All-global | 2.569622 | 37.50% | 2,941,568 | 5,880,000 |

- C4/G*의 4.00 도달 토큰 절감률은 B0 대비 약 33.35%.
- 4.50에서는 동일한 첫 관측 시점에 도달했으므로 개선이 관측됐다고 쓰지 않음.
- 도달 토큰은 평가 간격에 따른 관측값이며 연속 시간의 정확한 도달 위치가 아님.
- 서로 다른 Tokenizer의 raw CE나 Tokens@Loss를 직접 비교하지 않음.

## 7. A5–A6 — 최종 구조·GPU 비용·Alignment 비교표

### A5. 최종 Hybrid / All-global

입력: results/vision-full-20261128/의 b0.json, g0.json, c4.json, gstar.json 및 curves/all-summary.csv.

- 문서 §3.1의 최종 Hybrid/Global 행과 §3.5의 C4 GPU 행은 반영 완료됐다. 기존 수치를 유지하고 아래 측정 범위·조건을 확인한다.
- Accuracy, Params, forward latency median/p95, throughput, allocated/reserved VRAM, 학습 시간의 출처를 기록한다.
- GPU에 상주하는 입력의 classification forward, 전체 학습, VLM 생성 비용은 서로 다른 측정으로 표기한다.
- 메모리 단위 GiB/MiB와 batch 크기를 명시한다. Forward peak와 training peak를 섞지 않는다.
- 기존 13종 본학습 JSON에 forward_profile이 있으므로 단순한 표 공란을 재측정 사유로 삼지 않는다.
- C4의 6.817188864 GFLOPs는 results/final-report/vision-test.csv에 이미 있다. forward-flops.json 한 파일에 C4가 없다는 이유로 FLOPs 미측정이라고 판단하지 않는다.

### A6. Alignment 세 후보 비교

입력:

~~~
results/final-report/alignment.csv
results/vlm-20261128/alignment-selection.json
~~~

| 후보 | Caption VAL CE | 학습 target tokens | 샘플 노출 | Updates |
| --- | ---: | ---: | ---: | ---: |
| C4 | 4.786977 | 253,497 | 20,000 | 1,250 |
| G* | 4.792211 | 253,497 | 20,000 | 1,250 |
| B0 | 4.798284 | 253,497 | 20,000 | 1,250 |

- 현재 문서에 동일 조건의 세 후보 비교표가 반영 완료됐다. 위 기준값·원본과 대조하고 중복 삽입하지 않는다.
- 데이터 노출과 LR schedule의 동일성은 원본 hash 기록으로 확인한다.
- C4의 VAL CE가 가장 낮아 선택됐음을 설명하되 작은 차이를 통계적 유의성으로 확대하지 않는다.

## 8. A7–A8 — 추론 비용과 Tokenizer 처리량

### A7. VLM 추론 비용

입력:

~~~
results/final-report/inference-costs.csv
results/final-evaluation/visual-smol/summary.json
~~~

- 모델: Joint / Instruction SFT / Full SFT / LoRA SFT / SmolVLM-256M.
- 측정 범위: fixed greedy profile / TextVQA / DocVQA / K-MMBench.
- CSV에 총 20행이 있다. 문서에는 5모델의 고정 입력 추론 비용표가 이미 반영됐다. 기존 표를 유지하고 벤치마크별 집계는 필요 시 원본·부록으로 연결한다.

| 결과표에 포함할 항목 | 주의점 |
| --- | --- |
| End-to-end wall latency median/p95 | 전체 사용자 체감 파이프라인 비용 |
| 전처리·모델 실행 시간 | 서로 다른 구간의 median을 더해 전체 median으로 간주하지 않음 |
| CUDA elapsed median/p95 | Wall 시간과 구분 |
| Peak allocated/reserved VRAM | 두 지표를 구분 |
| 생성 위치 수와 위치/초 | Tokenizer·생성 길이 차이를 함께 명시 |
| 실제 이미지 입력 규모 | Processor, frames/crops, visual/input positions 기록 |

- SmolVLM 고정 프로파일에는 원본 256×192, 처리 후 각 이미지 512×512, 총 13 frames(local 12/global 1), visual positions 832, 전체 input positions 879가 기록돼 있다.
- 이 숫자는 **고정 프로파일 이미지의 값**이다. 전체 벤치마크의 평균·범위라고 쓰지 않는다.
- 같은 질문에서도 생성 길이가 다를 수 있으므로 실제 파이프라인 비용과 같은 길이의 순수 연산 속도를 구분한다.
- SmolVLM은 외부 사전학습 기준 모델이며 자체 모델과 학습 데이터까지 통제한 구조 비교가 아님을 유지한다.
- K-MMBench의 invalid_choice/context_overflow는 평가된 실패다. 평가 미실행으로 다시 분류하지 않는다. 정확도 분모와 시간 측정에 포함된 건수도 구분한다.

### A8. Tokenizer 인코딩 처리량

입력: results/tokenizer-comparison-200m.json 및 기존 PNG.

- BPE32K / SuperBPE32K / SuperBPE64K / Motif 원본의 압축·복원 표와 그래프, 한국어/영어 8행의 인코딩 tokens/s는 모두 반영 완료.
- 기존 encoding_seconds, encoding_tokens_per_second, encoding_utf8_bytes_per_second와 문서 값을 대조한다. Bytes/s는 비교 해석에 필요할 때 보조 열로 추가한다.
- 한국어/영어를 분리하고 actual_vocab도 기록한다.
- 같은 원문을 처리하는 효율은 bytes/s도 함께 보여준다. Tokenizer별 토큰 수가 달라 tokens/s만으로 속도 우열을 단정하지 않는다.
- 별도의 Tokenizer별 LLM 재학습이나 BPB 실험을 추가하지 않는다.

## 9. A9 — 실험 방법과 결과의 불일치 정리

| 현재 정리할 부분 | 요청 |
| --- | --- |
| Pilot/최종 2시점 설명과 6시점 설명 혼재 | 실제로 수행한 분석별 시점·대표 모델을 기준으로 §2.7을 수정 |
| 기본 GPU 효율 표의 Pilot/본학습 조건 혼재 | B0 등 기존 행과 C4 행의 측정 단계·조건을 확인하고 같은 본학습 forward_profile을 기준으로 정리. Operator 표의 B0/C4는 이미 step 18,750으로 통일됨 |
| 대표 5종의 6시점 분석과 C4 최종 추가 분석 | 두 범위를 구분해 명시. C4 최종 진단은 완료됐으므로 재측정하지 않음 |
| CPU BF16 mapping 분석과 GPU 분석 | 실행 장치·dtype·집계 조건을 구분해 표기 |
| 문서의 미완료 표기와 실제 결과 불일치 | 최신 원본을 기준으로 완료 상태와 링크 갱신 |

문서 작성 방식도 유지한다.

- 실험 방법: 대상·설정·절차·지표·선정 규칙.
- 실험 결과: 실측 표·그래프·선정 결과·해석.
- 방법 표에 “최종 결정” 같은 결과 열을 다시 만들지 않는다.
- 설정은 표로 정리하고, 본문은 짧은 개조식으로 작성한다.
- 소제목·문단 간격을 확보하고 긴 bullet 나열을 피한다.
- 지식 증류를 현재 필수 실험으로 되돌리지 않는다.

## 10. B1 — 완료된 Kernel 추적과 미확보 Roofline 카운터

### 최신 근거

~~~
results/final-evaluation/b0-operator-profile.json
results/final-evaluation/c4-operator-profile.json
results/final-evaluation/kernel-activity.json
results/final-evaluation/kernel-time-shares.png
results/final-evaluation/operator-latency.png
results/final-evaluation/roofline-counter-access.json
~~~

| 항목 | 최신 상태 |
| --- | --- |
| 최종 B0/C4 operator 지연 | CUDA event로 측정 완료 |
| 개별 CUDA kernel 추적 | 격리한 CUPTI 13.2.86으로 완료. kernel-activity.json에 기록 |
| Kernel 비중·operator 지연 그림 | 생성 및 구글 문서 반영 완료 |
| CUPTI 12.8 | 기존 INVALID_DEVICE 오류 기록은 이 버전에 해당 |
| CUPTI 13.2 카운터 접근 | 초기화 성공, 카운터 데이터 읽기 오류 35: INSUFFICIENT_PRIVILEGES |
| 장치 권한 상태 | RmProfilingAdminOnly=1, 일반 계정에 CAP_SYS_ADMIN 없음 |
| DRAM bytes / Arithmetic Intensity / 실측 Roofline 점 | 미확보, N/A |

### 요청

1. 최신 kernel-activity.json과 카운터 접근 진단을 기준으로 상태를 유지한다.
2. 기존 operator JSON의 빈 device_kernel_trace만 보고 최신 커널 추적까지 실패했다고 판단하지 않는다.
3. CUDA event 기반 operator 지연 중앙값과 CUPTI kernel 지속 시간 합·비중을 구분한다. 둘을 같은 시간 통계로 해석하지 않는다.
4. 이미 완료된 kernel 측정을 중복 실행하지 않는다. 최종 B0/C4는 같은 step 18,750이며 기존 자료를 재사용한다.
5. DRAM 카운터는 실제 접근 권한이 확보된 환경에서만 기존 체크포인트·입력 조건으로 재측정할 수 있다. 이 요청만으로 관리자 권한을 우회하거나 드라이버 보안 설정을 변경하지 않는다.
6. 권한이 없으면 오류 근거와 N/A를 유지하고 후처리·보고 작업을 완료한다. 모델 재학습·환경 재설치·다른 GPU 도입을 추가하지 않는다.

- VRAM 사용량을 DRAM 전송량으로 대체하지 않는다.
- 이론 FLOPs/추정 메모리량을 실제 카운터 측정값처럼 표시하지 않는다.
- 개별 kernel 시간을 확보했다는 사실만으로 DRAM 전송량과 Roofline까지 측정했다고 보고하지 않는다.

## 11. 이미 완료된 평가 — 중복 실행하지 않을 항목

| 항목 | 근거 |
| --- | --- |
| 내부 12종 + DeiT-S/16의 Vision 실험 | results/vision-full-20261128/curves/all-summary.csv |
| ImageNet-100 Test의 B0/C4/DeiT 비교 | results/final-report/vision-test.csv |
| KoBEST·KMMLU 한국어 평가 | results/final-report/language-benchmarks.csv |
| 5개 VLM의 TextVQA·DocVQA·K-MMBench 평가 | results/final-report/visual-benchmarks.csv |
| Full SFT–LoRA 동일 데이터/target/update 예산 비교 | results/final-report/post-training.csv, cp5-comparison.csv |
| 공통 Decoder 200M 학습·검증 곡선 | results/language-loss-200m/ |
| Tokenizer 압축·복원 비교 | results/tokenizer-comparison-200m.json |
| Activation outlier·mHC mapping 분석 | 기존 representations/ 및 mapping-outliers-cpu/ 결과 |

Full SFT–LoRA는 동일 데이터·target·update 예산 비교다. GPU 시간까지 같은 실험이었다고 표현하지 않는다.

## 12. 산출물과 완료 보고

### 산출물

기존 저장소 규칙에 맞춰 저장한다. 새 파일명은 기존 파일과 구분하고 아래 항목의 실제 경로를 최종 보고한다.

| 산출물 | 포함 내용 |
| --- | --- |
| 재현 가능한 후처리 코드 | 기존 CSV/JSON에서 그림·표를 만드는 실행 방법 |
| Rank·entropy 변화 그림 | 6시점과 지표·모델별 변화 |
| FFN 가중치 그림·표 | SwiGLU vs Gated PolyNorm의 gate/up/down 분석 |
| Landscape·loss 그림 | 기존 그림 재사용 또는 가독성을 위한 재배치 |
| 최종 비교표 | Hybrid/Global, Tokens@Loss, Alignment, GPU/VLM 비용, Tokenizer 처리량 |
| 분석 보완 보고서 | 새로 보완한 항목과 기존 완료 항목을 구분. 관측 결과·해석·제약·원본 경로·문서 반영 위치 |
| 재현 정보 | 코드 commit, 입력 파일, 체크포인트/샘플 provenance, 실행 명령 |
| Roofline 상태 | Kernel 추적은 완료, DRAM/AI는 접근 권한 부족으로 미측정이라는 현재 상태와 근거 |

- 그림은 가능하면 PNG와 SVG/PDF를 함께 제공한다.
- 불필요하게 그림 수를 늘리지 말고 관련 지표는 패널로 묶는다.
- 실제 렌더링에서 제목·축·범례·단위·글자 잘림을 확인한다.
- 기존 측정값에서 만든 그림에는 가상 데이터나 예시 곡선을 섞지 않는다.

### 구글 문서 반영 위치

| 문서 절 | 보완 |
| --- | --- |
| §2.7 분석 배정과 측정 절차 | 실제 대표군·시점·측정 환경과 일치시킴 |
| §3.1 아키텍처 비교 | 최종 Hybrid/Global 및 Alignment 선정 근거 |
| §3.2 Training Loss와 Token Efficiency | 실제 곡선과 최종 후보 수치 |
| §3.3 Rank와 Entropy | 시점별·층별·FFN 가중치 분석 |
| §3.4 Loss Landscape와 Activation Outlier | 실제 landscape 그림과 해석 |
| §3.5 GPU 효율과 Kernel 분석 | 최종 후보 비용, 동일 단계 operator 비교, Roofline 상태 |
| §3.6 공개 모델과 벤치마크 비교 | 추론 비용·실제 입력 규모 |
| §3.7 Tokenizer 통계 비교 | 처리량·실제 vocabulary 크기 |

현재 환경에서 Google Docs 편집이 가능하면 해당 절에 반영한다. 편집 도구가 없으면 삽입용 Markdown·표·그림과 정확한 위치를 제공하고, 문서에 반영했다고 보고하지 않는다.

### 완료 체크리스트

2026-12-02 실행 및 검증 결과는 [분석 보완 보고서](results/analysis-followup-20261202/README.md)에 기록했다.

- [x] 지식 증류·GDA·추가 seed·새 데이터 실험을 되살리지 않았음
- [x] 기존 완료 결과를 확인하고 중복 학습·평가를 피했음
- [x] 6시점 rank·entropy 변화 그림을 만들었음
- [x] SwiGLU–PolyNorm gate/up/down 분석을 만들었음
- [x] 기존 최종 landscape·Vision loss 그림을 유지하고 필요한 시점별 비교만 보완했음
- [x] 이미 반영된 최종 후보·Alignment·GPU/VLM 비용 표를 원본과 대조했음
- [x] 기존 Tokenizer 처리량을 확인하고 방법/결과 불일치를 정리했음
- [x] Kernel 추적 완료와 Roofline DRAM/AI 미확보를 정확히 구분했음
- [x] 그림·표를 원시 파일로 재생성할 수 있음
- [x] 문서에 실제 반영한 항목과 파일만 준비한 항목을 구분해 보고했음

최종 답변은 **완료한 항목 / 산출물 경로 / 핵심 관측 결과 / 남은 문제와 이유** 순서로 작성해 줘. 숫자는 원시 결과에 근거해야 해. 기존 자료의 실제 누락이 확인되면 해당 항목과 근거를 남은 문제로 보고하고, 이번 요청만으로 새 학습을 시작하지 말아 줘.

