# CP-6 기출 문항 도메인 적응

**연구 질문**　동일한 Mini-Motif-VL이 국어·수학·영어 문항 이미지를 함께 학습한 뒤, 처음 보는 학년도의 각 과목 정답률이 어떻게 바뀌는가? C4 CP-5 Full SFT, SmolVLM-256M-Instruct와 VARCO-VISION-2.0-1.7B 각각의 적응 전후 차이를 같은 검증·시험 문항에서 비교한다.

## 자체 데이터셋 변경 근거

초기 CP-6 후보는 가족 사업장의 손글씨 주문 사진과 주문 메시지였다. 품목 표준명·방언·거래 단위가 주문자마다 달라, 정답을 만들려면 거래 맥락을 아는 사람이 주문별로 확인해야 한다. 이번 제출에서는 공식 정답과 배점을 대조할 수 있는 평가원 기출을 사용한다. 연구팀이 수행한 작업은 회차 선정, 문항과 공통 지문 이미지 연결, 정답·배점 정렬, 고정 분할 및 검수다. 문항의 출제 기관은 한국교육과정평가원이다. 이 변경은 선택 확장 CP-6에 적용한다. CP-1~CP-5의 학습·평가나 기존 2,000건 Full/LoRA 비교에는 CP-6 자료를 사용하지 않는다.

## 데이터와 분할

2022~2026학년도 고3 6월·9월 평가원 모의평가와 11월 본수능(홀수형)을 사용한다. 연도는 **학년도**다. 6월·9월·본수능은 각각 650문항이다. 모든 회차에 대해 국어 공통 34문항과 선택 2과목 각 11문항, 수학 공통 22문항과 선택 3과목 각 8문항, 영어 독해 18~45번을 포함한다. 수험생 개인은 선택과목 하나만 응시하므로 아래 배점 반영 득점률은 수험생의 100점 환산 원점수와 구별된다.

| 분할 | 학년도 | 회차 | 국어 | 수학 | 영어 독해 | 합계 |
|---|---|---:|---:|---:|---:|---:|
| Train | 2022~2024 | 9 | 504 | 414 | 252 | 1,170 |
| Val | 2025 | 3 | 168 | 138 | 84 | 390 |
| Test | 2026 | 3 | 168 | 138 | 84 | 390 |
| 전체 | 2022~2026 | 15 | 840 | 690 | 420 | 1,950 |

| 한 샘플의 구성 | 역할 |
|---|---|
| 문항 ID, 학년도, 회차, 과목, 선택과목, 문항 번호, 지문 그룹 | 문항 추적, 분할 고정, 과목별 집계 |
| 이미지 목록, 프롬프트 | 필요한 지문·문항·선택지를 순서대로 결합해 입력. 여러 문항이 한 페이지에 보일 때는 프롬프트가 대상 번호를 지정 |
| 정답, 인정 답안 목록, 응답 유형, 배점 | 학습 시 정답 토큰 구성, 평가 시 채점. 생성 프롬프트에서 제외 |
| 출처 URL, 원문 쪽수, 이미지 크기와 SHA-256 | 공식 회차·자료 대조, 입력 파일 검증 |

객관식 1,755문항과 수학 정수 단답형 195문항을 수록했다. 공통 문항과 홀짝형 중복을 제거하고, 같은 회차와 지문을 한 분할에 묶었다. 설치 시 고정 ID와 순서, 분할 간 문항·지문 그룹·동일 이미지 해시 중복을 검사한다. 같은 내용을 다시 쓴 유사 지문과 외부 모델의 기출 사전 노출 여부는 별도 한계다. 일부 국어 문항은 공유 지문과 매체 도표 보존을 위해 원문 페이지를 사용한다.

[문항 ID와 분할](../data/manifests/csat_2022_2026.csv) · [15개 회차와 EBSi 출처](../data/manifests/csat_sessions.csv) · [상세 연구계획서 §2.5.5·§2.5.7·§2.6.7·§3.6.5](https://docs.google.com/document/d/1Pz29BPBFuvi40DFzrqL5UWG7N59czNQ2zUftlitu32E/edit)

## 파인튜닝 조건

| 항목 | 설정 |
|---|---|
| 시작점 | 프로젝트에서 처음부터 학습한 C4의 최종 CP-5 Full SFT. 새 LoRA를 GDLA 12층 × 5개 투영에 부착 |
| 갱신 범위 | LoRA 466,944개 파라미터, rank 8, alpha 16, dropout 0. 원 가중치와 expert routing bias 고정 |
| 입력·목표 | 비율 유지 224×224, 시각 49토큰, 시각·텍스트를 합쳐 최대 512토큰. 정답과 EOS에 대한 교차엔트로피(CE), MoE 보조손실 별도 기록 |
| 학습량 | 세 과목을 합쳐 seed 42로 섞어 1 epoch. microbatch 1, 누적 16, 74회 업데이트. 마지막 2문항도 실제 정답 토큰 수로 정규화 |
| 최적화 | AdamW, β₁ 0.9, β₂ 0.95, ε 10⁻⁸, weight decay 0.05, gradient norm clip 1.0, BF16 및 gradient checkpointing |
| 학습률 | 처음 4회 선형 warmup, 이후 peak 10⁻⁵에서 10⁻⁶까지 cosine decay |
| 선택 | 업데이트 0·19·37·56·74의 Val 국어·수학·영어 정답률 단순평균 최대. 동률이면 정답 토큰 CE가 낮은 순, 이어서 이른 업데이트 순 |
| 추론 | Greedy decoding, 새 토큰 최대 8개. 모든 모델에 같은 원본 이미지·질문을 주고 모델별 공식 전처리를 적용 |

224 입력에서 국어 Train 크롭 450문항의 내용 영역 폭 중앙값은 50픽셀이었다. 작은 글씨나 수식은 판독이 어려울 수 있다. 실제 카메라나 AI 안경으로 촬영한 자료는 이번 평가 모집단에 포함되지 않는다. Pilot에서 입력 해상도·타일링·학습량 변경이 필요하면 근거를 기록하고 별도 조건을 승인받는다.

[고정 실험 설정과 해시](../configs/csat_lora.yaml) · [접근 권한이 있는 프로젝트 Drive](https://drive.google.com/drive/folders/1lTx8e9ZafpPSTcOxo-VcUtq6QE6Vxjcw) · [연구계획서의 기출 실험 설계](https://docs.google.com/document/d/1Pz29BPBFuvi40DFzrqL5UWG7N59czNQ2zUftlitu32E/edit)

## Ubuntu에서 데이터 준비와 Student 실행

프로젝트 루트에서 기존 CP-5 학습 환경을 사용한다. Drive에서 두 ZIP 조각을 `data-cache/` 아래에 내려받는다. 아래 명령은 고정된 SHA-256을 확인한 후 검증된 JSONL과 이미지만 설치한다. GitHub에는 처리 코드, 출처, 문항 ID·분할을 둔다. 기출 원본과 정답 묶음은 Drive 접근 권한을 통해 받는다.

[ZIP 조각 1](https://drive.google.com/file/d/1eEnLSbBsDHUPk-V3laDLMz0d6T40aWRO/view) · [ZIP 조각 2](https://drive.google.com/file/d/13bCLQc2u0YfuylvEVwKBQRUu4K411jJK/view)

```bash
set -euo pipefail
cat data-cache/csat_vlm_dataset.zip.001 data-cache/csat_vlm_dataset.zip.002 > data-cache/csat_vlm_dataset.zip
echo '7bc26e8d66fbac8c3fd863951444857d5b678ab92967ff137e05df11bef9dd95  data-cache/csat_vlm_dataset.zip' | sha256sum -c -

PY=.venv-tools/vlm-python/bin/python
DATA=data-cache/csat-2022-2026
RUN=runs/csat-c4-seed42
BASE=runs/vlm-series-20261128/extra_sft-c4/cp-5-sft-5965b98d398b/cp-5-sft.pt
TOK=data-cache/tokenizers-200m/super32/tokenizer.json
"$PY" -m data.csat --archive data-cache/csat_vlm_dataset.zip --output "$DATA"
ARGS=(--data "$DATA" --checkpoint "$BASE" --tokenizer "$TOK" --run "$RUN")
"$PY" -m training.exam_sft pilot "${ARGS[@]}"
```

Pilot의 마스크, 기울기, 추론과 VRAM 기록 및 Train의 글자 판독성을 확인한 뒤 아래 순서로 진행한다.

```bash
"$PY" -m training.exam_sft train "${ARGS[@]}"
"$PY" -m training.exam_sft test  "${ARGS[@]}"
```

학습이 중단됐을 때 같은 인자에 `--resume`을 붙여 마지막으로 저장된 업데이트부터 재개한다. `selection.json`은 Val로 잠근 시점과 누적 학습량을, `test/summary.json`은 적응 전과 선택 모델의 과목별 결과를 담는다. 0번째 업데이트가 선정되면 적응 전 Test 예측을 재사용한다.

## 평가와 결과표

과목별 정답률은 정답 문항 수를 전체 문항 수로, 배점 반영 득점률은 맞힌 문항의 배점 합을 해당 과목의 전체 배점 합으로 나눠 백분율로 보고한다. 대표 요약치는 세 과목 정답률의 단순평균이다. 수학은 객관식과 단답형을 추가로 나눠 보고한다. 무효 응답·누락·문맥 초과·추론 오류는 해당 문항의 오답으로 집계한다. 공식 복수 정답은 인정 답안 중 하나와 일치하면 정답이다.

비교 표에는 Mini-Motif, SmolVLM, VARCO, Qwen3-VL-2B-Instruct 각각의 기출 적응 전·후를 싣는다. 각 모델의 언어 디코더 attention에 rank 8, alpha 16, dropout 0의 LoRA를 적용한다. 외부 모델은 Q/K/V/O 투영에 적용하며 비전 모듈·커넥터·기반 가중치·bias는 동결한다. C4와 같은 문항 순서, 74회 업데이트, 학습률, 검증 시점과 선정 규칙을 사용한다. 각 모델의 기본 전처리·토크나이저·응답 종료 토큰을 쓰므로 입력 크기, 실제 정답 토큰 수와 학습 파라미터 수는 다를 수 있다. 각 모델의 과목별·평균 정답률, 유효 답안·형식 오류 및 번호 분포를 함께 보고한다. 공개 기출에 대한 원 모델의 사전 노출은 미확인이다.

고정 HF revision의 Val 기준선을 먼저 생성한 뒤 다음을 실행한다. 외부 모델을 순차 실행하며 중단 후 같은 명령은 마지막으로 완료한 update에서 이어간다. step 0 Val에서 기존 추론을 재사용하기 전 고정 간격 원문 재현을 검사하고 390건의 응답 CE를 측정한다. step 19/37/56/74의 Val과 최종 Test는 원본 프롬프트에서 새로 생성한다. 각 업데이트의 CE는 누적 배치의 정답·EOS 토큰 수로 정규화한다.

```bash
EXT_PY="${EXT_PY:-$PY}"
"$EXT_PY" -m training.external_exam_lora --model smol --data "$DATA"
"$EXT_PY" -m training.external_exam_lora --model varco --data "$DATA"
"$EXT_PY" -m training.external_exam_lora --model qwen --data "$DATA"
```

VARCO는 길게 결합한 지문에서 동결된 SigLIP의 26개 층 출력을 모두 보관하면 8 GiB GPU에서 메모리 부족이 발생했다. 기본 모델이 요청하는 마지막 encoder 출력(최종 layer norm 전)만 전달한다. 같은 해상도와 타일 순서에서 실제 Train 타일 2개의 BF16 값을 기본 구현과 원소별 대조한 뒤 학습한다. 고정 Val 다섯 문항의 초기 생성 문자열도 이전 기본 모델과 대조한다. 토크나이저가 모델 정보를 조회하는 환경에서는 오프라인 모드를 해제하고 이미 내려받은 고정 리비전 캐시를 사용한다.

각 모델의 원시 로그·중간 가중치·optimizer/RNG·Val 응답·선정 기록·Test 응답은 `runs/csat-external-lora/{smol,varco}/`에 둔다. 시작·종료 모델의 revision, 토크나이저, 데이터 분할과 소스 해시를 대조한다.

### 외부 VLM 실행과 결과 저장

비교 모델은 고정된 Hugging Face 커밋의 공개 가중치와 프로세서를 사용한다. 해당 가중치를 처음 받을 때 네트워크가 필요하다. 외부 평가용 Python 환경에는 호환되는 PyTorch·torchvision, Pillow, PyYAML 및 Transformers 4.57.3을 준비한다. `EXT_PY`에는 해당 인터프리터를 지정한다. 먼저 Val에서 외부 모델의 입출력을 검증한다. C4 기출 LoRA 체크포인트를 Val로 선정한 뒤, 고정된 조건에서 외부 모델도 `SPLIT=test`로 한 번 평가한다.

```bash
EXT_PY="${EXT_PY:-$PY}"
SPLIT=val
for MODEL in smol varco qwen; do
  OUT="runs/csat-external/$MODEL/$SPLIT"
  "$EXT_PY" -m evaluation.csat_external --root "$DATA" --split "$SPLIT" --model "$MODEL" --output "$OUT"
  "$PY" -m evaluation.csat --gold "$DATA/dataset/$SPLIT.jsonl" --predictions "$OUT/predictions.jsonl" --output "$OUT/scores"
done
```

외부 생성이 중단되면 같은 출력 폴더로 다시 실행한다. Qwen의 기본 리비전은 `89644892e4d85e24eaac8bacfd4f463576704203`이다. 학습에는 채팅 답변을 닫는 토크나이저 EOS 하나를 붙이고 추론에는 원 모델의 종료 ID 목록을 유지한다. Student와 세 외부 모델의 전후 Test가 모두 끝나면 다음 명령이 같은 문항·정답·배점에 대한 결과만 모아 `comparison.csv`와 `comparison.png`를 쓴다. 그림을 생성할 Python 환경에는 Matplotlib가 필요하다.

```bash
"$PY" -m analysis.csat_comparison --gold "$DATA/dataset/test.jsonl" \
  --run "C4 CP-5=$RUN/test/unadapted.json" --run "C4 + exam LoRA=$RUN/test/selected.json" \
  --run "SmolVLM=runs/csat-external/smol/test/scores" \
  --run "SmolVLM + exam LoRA=runs/csat-external-lora/smol/test.json" \
  --run "VARCO=runs/csat-external/varco/test/scores" --run "VARCO + exam LoRA=runs/csat-external-lora/varco/test.json" \
  --run "Qwen3-VL=runs/csat-external/qwen/test/scores" --run "Qwen3-VL + exam LoRA=runs/csat-external-lora/qwen/test.json" \
  --output results/csat-qwen-20261204/comparison --plot
```

### 동일 문항의 기출 적응 전후 결과

2026학년도 Test 390문항에서 세 과목 정답률의 단순평균과 유효 답안을 비교했다.

| 모델 | 과목 평균 정답률 (전 → 후) | 정답 수 (전 → 후) | 유효 답안 수 (전 → 후) |
|---|---:|---:|---:|
| Mini-Motif-VL C4 | 0.00% → 1.59% | 0 → 5 | 9 → 20 |
| SmolVLM-256M-Instruct | 0.68% → 0.44% | 3 → 2 | 16 → 17 |
| VARCO-VISION-2.0-1.7B | 12.50% → 13.93% | 48 → 47 | 180 → 193 |
| Qwen3-VL-2B-Instruct | 13.89% → 15.73% | 49 → 57 | 168 → 217 |

Mini-Motif의 적응 후 유효 답안은 모두 4였다. SmolVLM은 정답이던 수학 한 문항을 잃었다. VARCO의 문항별 대응에서는 새 정답 13개, 잃은 정답 14개였다. 국어는 168문항 중 10개를 덜 맞혔고, 영어는 84문항 중 8개를 더 맞혔다. 과목마다 같은 비중을 주므로 전체 정답 수가 한 개 줄어도 과목 평균은 올랐다. 모델별 사전학습 데이터와 이미지 처리 방식이 다르고 단일 seed를 측정했다.

[과목별 정답률과 배점 득점률](../results/csat-qwen-20261204/comparison/comparison.csv) · [비교 그림](../results/csat-qwen-20261204/comparison/comparison.png) · [SmolVLM 검증·Test](../results/csat-adapted-20261203/smol.json) · [VARCO 검증·Test](../results/csat-adapted-20261203/varco.json) · [Qwen 검증·Test](../results/csat-qwen-20261204/qwen.json)

## 기출 브라우저 데모와 실패 분석

저장소 루트에서 기존 VLM 환경을 사용한다. CP-5, 선정된 CP-6 어댑터, 토크나이저와 기출 데이터가 필요하다.

```bash
.venv-tools/vlm-python/bin/python -m pip install Flask==3.1.2
OMP_NUM_THREADS=2 .venv-tools/vlm-python/bin/python -m demo.exam_browser --port 5056
```

로컬 브라우저에서 http://127.0.0.1:5056 을 연다. VS Code Remote에서는 포트 5056을 전달한다. 2025학년도 검증 문항을 고르면 지문과 보기를 원래 순서로 보여준다. ‘원본으로 추론’은 실제 CP-6 자유 생성 응답을 공통 채점기로 판정한다. 객관식의 ‘다른 이미지로 추론’은 같은 과목의 다른 지문을 넣고 원래 질문·공식 답을 유지한다. 화면에는 실제 입력한 이미지 ID와 가공 전 응답을 표시한다.

| 관측한 현상 | 가능한 설명과 한계 | 다음에 비교할 조건 |
|---|---|---|
| 2026학년도 Test에서 기출 적응 전 0/390, 후 5/390. 후자의 유효 응답 20개가 모두 4였고 370개는 형식 오류였다. | 짧은 정답을 출력하는 규칙과 특정 번호에 대한 편향이 점수에 영향을 주었다. 학습 1,170문항의 응답은 EOS 포함 2,347토큰이었다. | 같은 검증 문항에서 자유 생성과 선택지 점수화를 병기하고, 번호별 예측 분포와 항상 같은 번호를 택하는 기준선을 함께 비교한다. |
| Val 객관식 351개에서 선택지 점수화로 원본 67개, 교체 65개 정답. 325개에서 선택이 그대로였다. 큰 숫자 읽기는 CP-5와 CP-6 모두 100번 전부 1이었다. | 이 조건에서 올바른 이미지가 답에 기여한다는 증거가 약하다. 어떤 내부 모듈이 원인인지는 이 측정으로 특정할 수 없다. | 같은 부모와 학습 토큰 예산에서 OCR·이미지 의존 문답의 비중만 바꾼다. 새로운 글꼴과 실제 문서에서 원본과 교체 입력 간 차이를 확인한다. |
| CP-6에서 지문을 포함한 원본 33/156, 문항만 확대 34/156. 기존 전처리는 224×224, 시각 토큰은 49개다. | 작은 글자 손실은 가능한 원인이다. 확대할 때 공통 지문도 빠져 해상도의 효과를 분리하지 못했다. | 전체 지문·문항 내용을 보존하고 동일한 순서로 입력한 뒤 해상도 또는 타일링 조건 하나만 바꿔 글자 판독과 문항 정답률을 함께 측정한다. |

언어 사전학습 200M targets와 멀티모달 학습량도 원인 후보다. 외부 모델과는 시각 인코더·데이터·언어 사전학습이 함께 달라 점수 차이의 원인을 하나로 단정할 수 없다. 시각 입력을 제거한 텍스트 전사본으로 같은 문제를 풀게 하는 실험은 판독 이후의 언어 이해 병목을 구분하는 후속 과제다. 위 개선 실험의 효과는 아직 측정하지 않았다.

[기출 Test](../results/csat-20261202/cp6-test.json) · [이미지 교체](../results/csat-20261202/choice-diagnostic-val.json) · [숫자 읽기 및 문항 확대](../results/csat-20261202/readability-val.json)

### 정답과 한국어 풀이의 공동 생성

Qwen3-VL-2B의 원본에서 시작해 답 전용 실험과 같은 문항, 순서, LoRA, LR, 1 epoch·74회 업데이트로 학습한다. 새 ZIP의 answer 전체와 채팅 EOS가 지도 신호다. 입력에는 원본 이미지와 과목별 지시문만 넣는다. 첫 줄은 정답, 다음 줄은 풀이이며 생성 상한은 320토큰이다. Val에서는 첫 줄이 끝나면 탐욕 생성을 멈추고 공식 답을 채점한다. 동점일 때 비교하는 CE는 전체 정답·풀이 목표를 사용한다. 선정한 모델의 Test에서는 두 줄을 모두 생성한다. 풀이 참조문은 모델 작성본이다.

```bash
export PYTHONPATH="$PWD/runs/roofline-enabled/external-deps:$PWD"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv-tools/vlm-python/bin/python -u -m training.external_exam_lora --model qwen \
  --rationale-archive data-cache/csat_vlm_answer_and_rationale_1950.zip \
  --output runs/csat-rationale-20261207
```

같은 비교를 SmolVLM, VARCO와 C4에 적용하는 명령은 `bash scripts/run_remaining_exam_rationales.sh`다. 각 모델의 기존 답 전용 어댑터와 공동 생성 어댑터에 같은 두 줄 지시문을 준다. C4는 CP-5에서 기존 언어 attention LoRA와 라우팅 정책을 사용하고, 전체 응답으로 CE를 구한다. Val 정답 점수가 더 이상 바뀔 수 없으면 첫 줄 디코딩을 끝내고, Test에서는 EOS 또는 320토큰까지 생성한다. 과목별·평균 정답률, 풀이 출력 수, 참조 풀이 대비 문자 bigram F1을 함께 기록한다.
