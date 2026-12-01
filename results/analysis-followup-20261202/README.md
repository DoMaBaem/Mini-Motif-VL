# Vision 학습 중 표현 변화와 비용 비교

[분석 보완 요청서](../../ANALYSIS_FOLLOWUP_2026-12-02.md)의 A1–A9와 B1을 확인했다. A1–A3에 필요한 학습과 진단은 이미 수행돼 있었다. 이번 보완에서는 저장된 계측값으로 시점별 비교를 만들고, A5·A9에서 서로 다른 학습 단계의 값이 섞인 비교표를 수정했다. 학습과 GPU forward를 추가 실행하지 않았다.

## 여섯 시점에서 달라진 점

| 분석 및 문서 위치 | 관측 결과 | 원자료 기반 산출물 |
| --- | --- | --- |
| A1 · Q/K/V/O와 hidden, §3.3 그림 8b | B0에서 Q stable rank의 8층 평균은 초기 97.28에서 최종 20.75로 감소했다. 같은 기간 hidden stable rank는 1.64에서 2.72로 증가했다. 최종 B0의 Q/K/V/O 값은 각각 20.75/29.09/24.76/13.70이었다. | [원자료 집계 CSV](rank-trajectory.csv) · [그림 PDF](rank-trajectory.pdf) |
| A1 · Attention entropy, §3.3 그림 9b | Global 두 층에서 최종 B0 MHA의 정규화 entropy는 0.6324였다. A1의 signal·noise는 0.7162·0.8049, 절댓값 정규화 차분은 0.7972였다. Window 6개 층은 별도로 집계했다. | [집계 CSV](attention-trajectory.csv) · [그림 PDF](attention-trajectory.pdf) |
| A2 · FFN 가중치, §3.3 그림 8c와 표 | 최종 8층의 gate stable rank는 SwiGLU(B0) 22.5304, Gated PolyNorm(F2) 44.7252였고, spectral entropy는 5.3809·5.6383 nat였다. 최종 1층에서는 gate stable rank가 B0 41.30, F2 33.38로 순서가 달랐다. 표는 원시 가중치별 절대값, 그림은 F2에서 B0를 뺀 값이다. | [gate·up·down CSV](ffn-spectra.csv) · [그림 PDF](ffn-spectra.pdf) |
| A3 · 국소 Loss Landscape, §3.4 그림 10b | 초기 격자 내 CE 범위(max−min)는 B0/R1/R2에서 0.00543/0.00546/0.00546 nat, 최종 시점에는 0.15723/0.18126/0.13248 nat였다. 초기 R1·R2의 격자값이 일치했다. 최종 중심 CE는 각각 3.24811/3.25873/3.15663이었다. | [18개 단면과 해시](landscape-trajectory.csv) · [그림 PDF](landscape-trajectory.pdf) |

표현 진단은 Seed 42에서 B0·A1·F2·R1·R2를 0/1,875/4,688/9,375/14,063/18,750 step에 측정한 결과다. 고정 VAL 256장과 체크포인트 30개를 대조했다. 1–8층의 지표를 같은 가중치로 평균했다. Hidden은 이미지별 비중심화 196×384 행렬을 먼저 집계했다. Q/K/V/O는 각각 384×384이며 A1은 signal Q와 noise Q를 별도로 갖는다. 특잇값 에너지 비율을 p라 할 때 stable rank는 1/max(p), spectral entropy H는 −Σp log p, effective rank는 행렬별 exp(H)다. Hidden 그림의 정규화 분모는 log(196)이다. Attention의 절대 차분은 |signal−λ·noise|를 행별로 정규화한 보조 분포다. 원래 층별 값은 [가중치·hidden·Attention CSV](../vision-full-20261128/diagnostics/representations/)에서 추적할 수 있다. 입력 해시와 집계 규칙은 [검증 기록](representation-trajectory-inputs.json)에 있다. C4의 추가 진단 범위는 [마지막 시점](../vision-full-20261128/diagnostics/c4-final/)이다.

FFN 비교는 B0·F2의 체크포인트 12개와 원시 특잇값 배열 288개의 stable rank·entropy를 대조했다. 8층 hidden stable rank는 최종 B0 1.808, F2 1.825였으며 VAL Top-1은 33.14%와 34.72%였다. 한 층의 gate rank 차이로 검증 성능 차이의 원인을 특정할 수 없다.

Landscape는 동일 VAL 16장, 세 모델, 여섯 시점, 21×21 격자의 원시 측정점 7,938개를 사용했다. α·β 축 범위는 모두 ±0.1이며, 색은 각 중심을 뺀 ΔCE에 공통의 대칭 범위를 적용했다. 같은 이름·모양의 필터는 기본 난수 방향을 공유하지만 섭동의 크기는 각 시점의 필터 노름에 따라 달라진다. R1·R2에는 B0에 없는 매핑 투영도 있다. 따라서 수치는 선택한 두 방향의 국소 단면과 이 검증 배치에 한정된다. [원시 표면과 체크포인트별 근거](../vision-full-20261128/diagnostics/)

## 기존 측정 검증과 정정

| 항목 | 원본 대조 및 문서 반영 |
| --- | --- |
| A4 · Vision·Decoder 학습량 | Vision 13종의 재개 이력을 포함한 원시 학습 로그에서 18,750회 업데이트, 평균 Train CE, 최종 VAL CE·Top-1 및 두 목표 도달량 26개를 대조했다. 전체 곡선 PNG는 실행 폴더의 원본과 바이트가 일치했다. B0/C4/G*가 4.50에 도달한 첫 관측 시점은 동일하며, 4.00에서 C4/G*는 B0 대비 33.35% 적은 patch tokens를 썼다. §3.2의 기존 그림 6·7과 Decoder의 200M target-token 곡선을 유지했다. [Vision 수치](../vision-full-20261128/curves/all-summary.csv) · [Decoder 구간별 수치](../language-loss-200m/interval-ce.csv) |
| A5·A9 · Vision 비용 | §3.1과 §3.5의 동일 조건에서 C4/G*의 VAL Top-1은 38.10%/37.50%, 배치 지연 중앙값은 32.54/32.50 ms다. §3.5는 13종 모두 18,750 step의 GPU 상주 16×3×224×224 BF16 분류 순전파로 맞췄다. B0는 Pilot 표의 8.30 ms에서 본학습 측정값 9.04 ms로 정정했다. 본학습 B0의 순전파 peak allocated는 0.124 GiB, 학습 peak allocated는 0.354 GiB다. 모델별 p95·할당/예약 VRAM·처리량과 실제 훈련 시간·훈련 메모리는 [비용 CSV](vision-costs.csv)에 있다. 계산 GFLOPs는 실제 구성의 [forward 산식](../../analysis/vision_flops.py)을 사용했다. |
| A6 · Alignment | C4/G*/B0의 Caption VAL CE는 4.786977/4.792211/4.798284였다. 업데이트 1,250회, 캡션 노출 20,000건, 유효 응답 253,497토큰 및 노출·LR 일정 해시가 일치했다. §3.1의 기존 표 아래에 공통 예산을 명시했다. [원본](../final-report/alignment.csv) |
| A7 · VLM 추론 비용 | 5개 모델 각각 고정 입력 및 외부 과제 3종의 비용 20행을 확인했다. §3.6의 표는 256×192 합성 이미지, 한 문항, 100회 실행의 관측값이다. Student는 1프레임·시각 49·총 입력 63·생성 4개 위치, SmolVLM은 13프레임·시각 832·총 입력 879·생성 3개 위치였다. 구간별 중앙값의 합으로 전체 중앙값을 계산하지 않는다. K-MMBench 채점에는 실패 행을 포함하며, 정상 생성에 대한 지연 표본 수는 별도다. [측정 범위별 원본](../final-report/inference-costs.csv) |
| A8 · Tokenizer | 4종 × 2개 언어에서 실제 어휘 수, 초당 인코딩 토큰 수 및 UTF-8 바이트 처리량을 원문 크기·인코딩 시간과 대조했다. §3.7에 MB/s(10⁶ bytes/s) 표를 추가했다. 같은 원문에서 SuperBPE 32K는 한국어 6.045, 영어 5.394 MB/s였다. [원본](../tokenizer-comparison-200m.json) |
| A9 · 분석 범위 | §2.7에 Pilot 100 step, 대표군 본학습 6시점, C4 최종 단일 시점을 분리했다. GPU block 진단과 CPU BF16 stream mapping을 구분했다. 기존 그림 8–12와 이전 실측은 보존했다. |
| B1 · Roofline | B0/C4 커널 시간과 비중은 CUPTI 13.2.86으로 측정 완료했다. DRAM 카운터 데이터 접근 시 오류 35가 발생해 DRAM bytes·AI·실측 Roofline 점은 N/A로 유지했다. [커널 시간](../final-evaluation/kernel-activity.json) · [권한 진단](../final-evaluation/roofline-counter-access.json) |

## 재현

입력 기준 커밋은 PR #65의 병합 커밋 `8d591a3e7345d7aa571733889728bc329ff4408f`이다. 출력은 이 디렉터리에 저장된다. 저장소 루트에서 다음 명령을 사용한다.

```bash
.venv/bin/python -m analysis.representation_trajectory
.venv/bin/python -m analysis.ffn_spectra_followup
.venv-tools/vlm-python/bin/python -m analysis.landscape_trajectory
python3 -m analysis.vision_cost_summary
```

Landscape의 로컬 원본 가중치까지 대조하려면 세 번째 명령에 `--verify-checkpoints`를 붙인다. 이 검증은 체크포인트 18개의 해시·step·분할과 교란 대상 가중치의 이름·모양을 확인한다. 기존 원시 측정과 표본 ID, 시점별 체크포인트 경로는 [표현 분석 provenance](../vision-full-20261128/diagnostics/representations/provenance.json)와 [landscape 요약](../vision-full-20261128/diagnostics/landscape-100pct/)에 기록돼 있다.
