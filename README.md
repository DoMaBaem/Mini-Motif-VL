# Mini-Motif-VL

시각지능학습 기말 프로젝트. Motif-3 기반 소형 비전·언어 모델의 구조와 학습 효율 비교 및 응답 증류 실험.

## RTX 5070 Ubuntu에서 B0 Pilot 실행

실험 호스트는 Ubuntu 26.04.1 LTS이며 프로젝트는 Python 3.12를 사용한다. PR #2가 병합된 `main`에서 실행한다.

```bash
git clone --branch main https://github.com/DoMaBaem/Mini-Motif-VL.git
cd Mini-Motif-VL
PYTHON_BIN=python3.12 bash scripts/run_b0_pilot.sh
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

### 실시간 콘솔 로그

`bash scripts/run_b0_pilot.sh`는 표준출력과 오류, 종료 코드를 실행별 파일에 보존한다. 다음 명령은 새 실행이 시작되어도 해당 로그를 계속 표시한다.

```bash
tail -n 40 -F runs/live.log
tail -n 40 -F runs/b0-pilot-latest.log
```

다른 단계도 같은 방식으로 실행할 수 있다. 단계별 최신 파일은 `runs/<이름>-latest.log`이며, 실행 디렉터리의 `console.log`에는 해당 실행 기록만 남는다. 학습 중에는 step별 JSONL 지표도 콘솔에 출력된다.

```bash
bash scripts/run_logged.sh validation .venv/bin/python -m unittest discover -s tests -v
```

### 10-epoch 본실험과 단계별 결과

`bash scripts/run_vision_series.sh`는 B0·A1·F1·F2·R1·R2·DeiT-S/16을 각각 끝까지 학습하고 최종 VAL 5,000장과 CP-1이 일치하는지 확인한다. 각 모델의 로그는 `runs/<variant>-full-latest.log`, 측정 결과는 `results/vision-full-20261128/<variant>.json`이다. 비교 기준은 `configs/vision/comparison_protocol.json`에 저장되어 있다. CUDA/SDPA 환경을 확인한 Python 3.12의 `.venv`와 timm 1.0.15를 사용한다.

개별 실험이 모두 끝나면 `.venv/bin/python scripts/run_vision_combinations.py`로 각 축의 후보를 선정하고 고유한 C1–C4와 G0/G*를 학습한다. 중복 구조는 기존 측정을 재사용한다. 최종 CE가 최저값의 1% 이내인 후보에서 두 Tokens@Loss 중 어느 쪽도 더 늦지 않고 적어도 한 목표에 더 일찍 도달한 후보를 우선한다. 이 기준으로 구분할 수 없는 후보는 VAL Top-1, 시간, 메모리 순으로 비교한다. 선정에는 Test를 사용하지 않는다. `selection-finalists.json`의 상위 두 후보와 B0가 Alignment 입력이다. 분석 경로에는 Matplotlib 3.10.8이 필요하다.

완료한 후보는 `python -m analysis.vision_milestone --results results/vision-full-20261128 --variant b0`처럼 등록한다. CP-1 SHA-256을 기준으로 EXPERIMENT_STATUS.md에 한 번만 기록한다. 한국어/영어 원문 분할, 세 종류의 tokenizer 학습, packing 및 Motif 비교는 CPU에서 `bash scripts/run_language_data.sh`로 연속 실행한다.

## 언어 및 멀티모달 단계

아래 명령은 GPU 실행용 진입점이다. 실측된 단계와 입력 준비 상태는 EXPERIMENT_STATUS.md에서 확인한다. 경로 변수는 해당 실험의 실제 파일 경로를 가리켜야 한다.

- 공통 LM은 한국어 140M과 영어 60M next-token targets를 처음부터 학습한다. VAL과 Test는 각각 한국어 350K와 영어 150K, SuperBPE 학습 원문은 200 MiB, 어휘는 32K다. 24,480 optimizer step 중 처음 1,224 step은 선형 warmup, 이후는 cosine decay다. 10/20/50/75/100/150/200M에 체크포인트를 남기고 10M마다 VAL을 측정한다. 후속 단계에는 200M 체크포인트를 사용한다. GPU 진단 환산은 35.23시간이며 예산은 40시간이다.
- 실시간 로그는 `tail -F runs/cp1-latest.log`, step별 CE·누적 토큰·LR과 체크포인트 SHA-256은 실행 디렉터리의 `metrics.jsonl`에 있다. 동일 코드·데이터·설정에서 중간 체크포인트로 재개할 때는 CP-1 실행 명령에 `--resume "$CHECKPOINT"`를 추가한다. 새 실행 디렉터리의 `run.json`에 부모 경로가 남는다. NumPy·Matplotlib 환경에서 `python -m analysis.language_curves --run "$CP1_RUN" --output "$LOSS_OUTPUT"`를 실행하면 부모 체크포인트까지의 이력을 연결한 원시 loss.csv, 구간 target 가중평균 interval-ce.csv, loss.png가 생성된다.
- FineWeb 원문 준비 환경은 datasets 의존 패키지와 `pyahocorasick==2.2.0`을 사용한다. `python -m data.fineweb_source --language ko --output ko-source.json`으로 첫 원본 파일을 검증하며 영어에는 `--language en`을 사용한다. `python -m data.prepare_documents --benchmarks data-cache/benchmark-inputs --output "$DOCS"`는 고정 revision의 캐시에서 문서를 읽어 외부 문항을 필터링하고 Seed 42로 중복 그룹을 분할한다. `--pool-bytes-per-target`은 원문 후보의 크기이며 packing이 최종 토큰 수를 검증한다.
- 언어 원문 디렉터리에는 `{train,val,test,heldout}-{ko,en}.jsonl`을 둔다. 각 행에는 `source, revision, id, group, text`가 필요하다. source는 승인된 Hugging Face 저장소 ID이고 revision은 해당 커밋이다. 외부 벤치마크 누수 검사를 마친 manifest를 입력한다. 검증기가 중복 문서 및 분할 간 그룹 충돌을 확인한다.
- SuperBPE 학습에는 upstream submodule의 tokenizers-superbpe 커밋 `757f2a55c0820ed47064e1fe473deea39b7b611b`의 Python 바인딩을 별도 환경에 설치한다. `BPE_PYTHON`은 그 인터프리터다. 최종 tokenizer.json을 표준 tokenizers 환경에서 읽는다. 단계 전환 시 기존 merge 순서를 확인한다. 64K 비교군에서 두 번째 pre-tokenizer로 분리되어 빈도가 0인 기존 쌍도 보존하려면 고정 fork 루트에서 `git apply /absolute/path/to/Mini-Motif-VL/tokenizer/preserve-inherited-merges.patch`를 적용하고 해당 Python 환경에서 `python -m pip install --no-deps ./bindings/python`로 빌드한다. 패치는 빈도 0인 기존 merge의 ID와 순위를 유지한다. `TEST_SUPERBPE_FORK=1 PYTHONPATH=tests python -m unittest test_superbpe_inheritance`로 확인한다.
- 기본 설정은 `configs/language/motif-routing.json`이다. 1부터 센 층 번호에서 1층은 Dense, 2층 2.4e-4, 3–5층 2e-4, 6–12층 1e-4이며 bias 갱신률은 1e-3이다. 학생의 층 번호와 원본 53층 모델의 zero-based `layer_id`를 구분한다. 실제 optimizer update마다 `task_ce`, `auxiliary_loss`와 `routing`을 별도로 기록한다. 각 층의 할당률은 top-2 전체 할당 수 기준(8개 합 1), gate entropy는 bias 전 정규화 점수의 토큰 평균, assignment entropy는 할당률의 Shannon entropy다. 단위는 nats. 최대/평균 부하 및 모집단 CV를 함께 남긴다. `ce`는 task CE와 동일하다.
- Motif의 sequence-wise auxiliary는 층 가중합 후 microbatch 간 평균한다. CE는 전체 유효 target으로 나눈다. 동결 Alignment에서는 auxiliary를 진단으로만 기록하고 Connector는 caption CE로 학습한다. 기준 커밋의 실제 Triton 커널을 CPU 인터프리터로 비교한 결과는 `results/motif-routing-parity.json`에 있다.
- 멀티모달 디렉터리에는 alignment/joint/sft/paired/val JSONL manifest와 상대 경로의 이미지를 둔다. 공통 필드는 id, revision, image, image_group, image_sha256, task, prompt, answer이다. image_sha256은 `data.imagenet100.image_hash`로 계산한다. paired에는 teacher_answer, teacher_revision, review가 추가된다. 검수 완료 건의 review 값은 accepted이다. 생성한 예측의 신뢰도와 자유형 사람 검수는 별도로 기록한다.
- Alignment, Joint, SFT는 `configs/multimodal/stages.json`에 따라 각각 1 epoch이다. 20K/10K/10K 표본에서 1,250/625/625 updates를 실행한다. Alignment의 모든 후보가 같은 표본 순서·connector 초기값·LR schedule을 사용하며 추가 학습은 VAL에 따라 별도로 제안한다. CP-5는 두 응답 집합의 유효 토큰 합계 중 작은 값으로 예산을 계산한다. `--resume`은 같은 설정으로 저장한 중간 체크포인트를 받는다.

```bash
for recipe in bpe32 super32 super64; do
  bash scripts/run_logged.sh "$recipe" "$BPE_PYTHON" -m tokenizer.train --recipe "$recipe" --documents "$DOCS" --output "$TOKENIZERS/$recipe" || break
done
python -m tokenizer.compare --documents "$DOCS" --bpe32 "$TOKENIZERS/bpe32/tokenizer.json" --super32 "$TOKENIZER" --super64 "$TOKENIZERS/super64/tokenizer.json" --motif "$MOTIF_JSON" --output tokenizer-results.json
python -m data.language --documents "$DOCS" --tokenizer "$TOKENIZER" --output "$PACKED"
bash scripts/run_logged.sh cp1 python -m training.language --data "$PACKED"
CP1_LANGUAGE="$CP1_RUN/cp-1-language-200m.pt"  # CP1_RUN은 완료된 LM 실행 디렉터리
bash scripts/run_logged.sh cp2 python -m training.multimodal --stage alignment --vision "$CP1_VISION" --language "$CP1_LANGUAGE" --data "$MM" --tokenizer "$TOKENIZER"
bash scripts/run_logged.sh cp3 python -m training.multimodal --stage joint --parent "$CP2" --data "$MM" --tokenizer "$TOKENIZER"
bash scripts/run_logged.sh cp4 python -m training.multimodal --stage sft --parent "$CP3" --data "$MM" --tokenizer "$TOKENIZER"
for stage in extra_sft kd; do
  bash scripts/run_logged.sh "$stage" python -m training.multimodal --stage "$stage" --parent "$CP4" --data "$MM" --tokenizer "$TOKENIZER" || break
done
python -m demo.generate --checkpoint "$VAL_SELECTED_CP" --tokenizer "$TOKENIZER" --image "$IMAGE" --prompt "$PROMPT"
```

C1–C4는 개별 축 VAL 선정 후 실행한다. `--variant c1` 등의 옵션과 함께 `--selection`으로 선정 기록 JSON을 지정한다. 파일에는 `attention`(b0/a1), `ffn`(b0/f1/f2), `residual`(b0/r1/r2)을 기록하고 G*에서는 `global_source`에 선정된 Hybrid ID를 넣는다. 이미 학습한 구성과 같으면 학습기가 재사용할 ID를 출력한다. 비증류 DeiT 대조군은 `python -m pip install timm==1.0.15` 후 동일 데이터와 학습 옵션으로 `--variant deit-s16 --full`을 사용한다.

Alignment의 한국어·영어 지시문은 `configs/multimodal/caption-prompts.json`에 고정했다. 기존 원천 색인에서 단계별 이미지·문답 목록을 생성하는 명령은 다음과 같다. 생성 전 환경변수 `MM`을 비어 있는 새 출력 경로로 지정하며, 이 서버에서는 대용량 데이터 볼륨에 저장한 뒤 `data-cache/multimodal`로 연결한다.

```bash
.venv-tools/vlm-python/bin/python -m data.prepare_multimodal \
  --pool data-cache/mm-source-pool/examples.sqlite \
  --external data-cache/visual-benchmarks --screening data-cache/benchmark-inputs \
  --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json \
  --caption-prompts configs/multimodal/caption-prompts.json --coco data-cache/coco2017 \
  --output "$MM"
```

단계별 연속 실행에는 `bash scripts/run_common_decoder.sh`와 `bash scripts/run_alignment_to_teacher.sh`를 사용한다. 기본 VLM 실행 위치는 `runs/vlm-series-20261128`이며 `VLM_RUNS`로 체크포인트 저장 경로를 지정할 수 있다. 후자는 모든 Alignment 후보의 동일한 표본 순서·학습량·scheduler를 확인한 뒤 마지막 Caption VAL CE로 선정하고 CP-3·4와 Teacher 응답 생성으로 이어간다. 사람 검수를 완료해 `paired.jsonl`을 확정한 뒤 `.venv-tools/vlm-python/bin/python scripts/run_vlm_series.py --phase cp5`를 실행한다. 각 분기는 같은 CP-4에서 출발하며, 최종 VAL을 기준으로 데모 체크포인트를 기록한다.

CP-5의 최초 Teacher 후보는 한국어 VQA 1,400건과 영어 VQA·TextVQA·DocVQA 각 200건이다. 예비 목록은 `.venv-tools/vlm-python/bin/python -m data.teacher_reserve --root data-cache/multimodal`로 고정한다. 기본 대기열은 예비 목록을 재사용하고, 새 데이터에서는 예비와 `input-verification.json`을 학습 전에 생성한다. 최초·예비 모두 기존 Alignment·Joint·SFT에서 사용한 이미지 그룹으로 제한하고 같은 이미지의 Joint·SFT 질문 및 외부 금지 본문을 제외한다. 원천 prompt와 정규화 질문의 대응은 `teacher-reserve/question-identities.jsonl`에 보존한다. 예비 후보 수와 해시는 `results/teacher-reserve.json`에 있다.

`bash scripts/run_reviewed_cp5_and_evaluation.sh`는 검수 결과를 적용해 부족한 과제에서만 새 질문을 가져온다. 최초의 `responses.sqlite`와 검수 기록은 `runs/vlm-series-20261128/teacher/`에 보존한다. 추가 생성은 그 아래 `round-001/`, `round-002/` 순서로 각 라운드의 후보, 생성 캐시, 요청과 결정을 남긴다. 자유형 질문은 해당 폴더의 `review-requests.jsonl`을 보고 `review_key`, `decision`(accepted 또는 rejected), `reviewer`, `confirmed_mode`(freeform/ocr/count/choice)를 포함하는 `review-decisions.jsonl`을 작성하면 재개한다. 최초 결정 파일 경로만 `TEACHER_REVIEWS`로 바꿀 수 있다. 각 라운드의 `replacement-audit.jsonl`에는 누적 통과 건수, 과제별 부족분, Student 문맥 초과 ID가 기록된다. 원래 과제별 정원을 채운 2,000건을 `paired.jsonl`로 저장한 뒤 두 분기가 같은 목록과 유효 target-token 예산을 사용한다.

`scripts/run_final_evaluation.py`는 VAL 선정 결과와 체크포인트 해시를 확인하고 내부 Test 및 외부 벤치마크를 평가한다. 고정 VAL의 과제별 첫 표본으로 실제 데모 응답을 생성한다.

### Teacher 응답 생성과 검수

Teacher 환경에는 PyTorch 2.7.1+cu128과 transformers 4.57.1이 필요하다. 원천·평가 간 누수 검사를 통과한 후보 manifest에는 paired 행의 공통 필드와 `review_mode`(`ocr`, `count`, `choice`, `freeform`)를 둔다. 동일 task의 보충 후보도 포함한다. `$MM`에 기존 sft/val/test manifest가 있어야 한다.

```bash
python -m data.teacher generate --root "$MM" --source "$CANDIDATES" --cache "$CACHE_DB"
python -m data.teacher export-review --root "$MM" --source "$CANDIDATES" --cache "$CACHE_DB" --output "$REVIEW_FILE"
python -m data.teacher finalize --root "$MM" --source "$CANDIDATES" --cache "$CACHE_DB" --reviews "$REVIEW_FILE" --output "$MM/paired.jsonl"
```

자유형 응답은 사람이 원본 이미지·질문·원천 정답과 대조하고 `decision`(accepted/rejected), `reviewer`, `confirmed_mode`를 입력한다. 마지막 명령은 검수 결과에 해당하는 응답 키와 과제별 수량을 확인한다. 생성 캐시는 SQLite에 질문별로 저장해 재개할 수 있다.

Vision 조합과 Alignment 후보 선정을 마치면 `scripts/run_vision_combinations.py`가 본학습 체크포인트의 진단 분석을 실행한다. `.venv/bin/python scripts/run_vision_diagnostics.py --list-checkpoints`로 대상 파일과 step을 확인할 수 있다. B0·A1·F2·R1·R2의 0/10/25/50/75/100% 시점에서 고정 VAL 256장의 layer별 지표를 저장한다. B0·R1·R2의 21×21 loss landscape는 같은 16장을 사용한다. 기본 대기열의 그림·CSV는 `results/vision-full-20261128/diagnostics/`, 원시 스펙트럼과 측정 기록은 `runs/vision-full-20261128-diagnostics/representations/`에 생성된다.


### 후속 실험 검증 결과

- [멀티모달 데이터](results/multimodal-manifests.json) 및 [Teacher 예비](results/teacher-reserve.json). 최초 2,000건과 예비 8,454건을 확보했다. 자유형 답변은 사람이 확인하고 수량·OCR·객관식은 확정 유형에 따라 원천 정답과 대조한다. 대기열은 중단된 단계의 실제 소스·부모·데이터 해시를 검사하고, 기존 optimizer·RNG·로그를 이어간다.
- [KoBEST·KMMLU 입력](results/language-evaluation-input-audit.json). 공식 구분 공백을 보존해 질문과 후보를 독립 인코딩한다. 고정 17,322개 후보의 NFC 원문을 전부 복원했다. 최종 점수는 선정된 모델로 평가할 때 기록한다.
- [CP-1의 170M까지 Train·VAL CE](results/language-loss-through-170m/loss.png)와 [Vision mapping 진단](results/vision-full-20261128/diagnostics/mapping-outliers-cpu/mapping-outliers.png). Vision 보조 분석은 동일 VAL 256장과 기존 가중치를 CPU BF16에서 사용했다. 최종 VLM 평가는 문항별 전처리·생성 시간, CUDA latency·VRAM, 문맥 초과 정보를 저장하고 중단 후 저장된 응답에서 점수를 복원한다.

### 학습 로그와 검수

현재 CP-1의 원시 로그는 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`이다. 아래 명령은 누적 target 수, CE, auxiliary loss를 한 줄씩 표시한다. [정기 검증표](results/language-validation-200m.csv)에서 같은 500K targets의 검증값을 비교할 수 있다.

```bash
tail -n 1 -F runs/cp1-language-299ca2b2f83b/metrics.jsonl | python3 -u -c 'import json,sys
for r in map(json.loads, sys.stdin):
    if r["event"] == "train":
        print(r["timestamp_utc"], r["step"], r["target_tokens"], r["task_ce"], r["auxiliary_loss"])'
```

`python -m analysis.language_milestone --watch 45`는 180M·190M·200M의 검증 로그를 읽어 CSV와 EXPERIMENT_STATUS.md에 기록한다. 200M에서는 최종 체크포인트의 SHA-256과 완료 요약도 검사한다. 노트북에서는 `journalctl --user -u mini-motif-cp1-milestones -f`로 이 서비스의 출력을 볼 수 있다.

Teacher가 검수 요청을 생성하면 노트북의 그래픽 세션에서 다음 명령으로 이미지·질문·응답을 한 건씩 확인한다. 결정은 해당 라운드에 즉시 저장되며 같은 명령으로 이어서 검수할 수 있다.

```bash
.venv-tools/vlm-python/bin/python scripts/review_teacher.py
```

원격 터미널에서는 AI 의견이 있는 미검수 문항만 HTML로 내보낼 수 있다. 첫 30문항 파일은 `runs/browser-review/teacher-review-30.html`에 있다. 파일을 검수자 기기로 내려받아 브라우저에서 열면 이미지 확대, AI 의견 확인, 사람 판정과 부분 결과 저장이 가능하다. **검수 결과 내려받기**로 저장한 JSONL을 서버로 가져와 다음 명령으로 반영한다.

```bash
.venv-tools/vlm-python/bin/python scripts/export_teacher_review.py --output runs/browser-review/teacher-review-30.html
.venv-tools/vlm-python/bin/python scripts/import_teacher_review.py /path/to/downloaded-decisions.jsonl
```

이미 같은 판정을 가져온 문항은 건너뛰며, 출처가 다른 키나 충돌하는 판정은 파일 단위로 거부한다.

### 최종 결과표와 제출 파일

[170M 시점 진행 발표자료](results/progress-170m.pptx)에는 Vision 13개 모델의 검증 결과와 CP-1의 토큰별 손실 곡선이 있다.

`bash scripts/run_reviewed_cp5_and_evaluation.sh`가 두 CP-5 분기와 최종 평가를 마치면 `results/final-report/`에 표·그래프, 데모 응답 및 출처별 해시를 생성한다. `runs/submission/`에는 소스 ZIP, 모델 카드, 한국어 발표자료와 자막·합성 내레이션을 포함한 5분 MP4를 생성한다. 소스 ZIP의 내용과 파일 권한을 지정한 Git 커밋과 대조한다.

최종 데모 폴더는 체크포인트 볼륨의 `runs/vlm-series-20261128/submission/student-demo/`에 생성된다. 이 폴더의 추론 가중치·모델 설정·SuperBPE 토크나이저·모델 카드를 함께 옮겨 사용할 수 있다. 제출 ZIP을 푼 저장소에서 프로젝트의 VLM 실행 환경과 `safetensors==0.8.0`을 사용한다. 아래 예시는 데모 폴더를 저장소 루트에 두었을 때의 명령이다.

```bash
python -m demo.generate --bundle student-demo --image example.jpg --prompt '이미지에 무엇이 있나요?'
```

발표자료의 Python 환경은 별도로 설치한다. 노트북에서 사용한 시스템 패키지는 `fonts-noto-cjk`, `libespeak-ng1`, `espeak-ng-data`다. 아래는 저장된 실측값을 사용해 진행 발표본을 만들거나 소스 ZIP만 다시 만드는 명령이다. 최종 평가를 마친 뒤 `--mode final`을 사용한다.

```bash
python3 -m venv .venv-tools/submission-python
.venv-tools/submission-python/bin/python -m pip install 'python-pptx==1.0.2' 'pillow==13.0.0' 'imageio-ffmpeg==0.6.0'
.venv-tools/submission-python/bin/python scripts/build_presentation.py --mode progress
.venv-tools/submission-python/bin/python scripts/build_presentation_video.py --mode progress
python3 scripts/prepare_submission.py --revision refs/remotes/origin/main --archive-only
```
