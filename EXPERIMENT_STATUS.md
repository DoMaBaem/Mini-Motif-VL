# Experiment status

## 2026-12-08 KST — 최종 코드·실험 데이터 정리

- [최종 자료와 재현 절차](docs/final-delivery.md)에 기출 두 라벨 버전과 구축 코드, 2025학년도 Val 기출 학습 전·후 표, 문항별 예측, 단계별 학습 지표와 Roofline 카운터를 연결했다. 최종 평가 SQLite 14개의 무결성을 검사했다.
- 기출 선정 어댑터 8개를 각각 기존 실험 해시와 대조했다. Qwen Flask 데모가 저장소 안의 어댑터를 사용하도록 경로를 수정했다. 원천 기출 이미지와 대형 체크포인트의 위치는 안내서에 기록했다.

## 2026-12-07 KST — 기출 정답·풀이 Qwen 전용 Flask 채팅 데모

- 발표 화면을 사용자 첨부 이미지와 질문으로 시작하는 채팅으로 구성했다. 정답·풀이 감독으로 학습한 Qwen3-VL-2B-Instruct의 검증 선정 74회 LoRA를 원본 해시와 대조해 로드한다. 같은 문제의 후속 질문에는 이미지와 이전 대화를 함께 전달하고 새 이미지를 첨부하면 해당 문제의 문맥을 시작한다.
- RTX 5070 Laptop에서 Firefox로 2026학년도 6월 수학 공통 1번 이미지를 업로드했다. 첫 질문과 후속 질문의 생성은 모델 준비 후 각각 4.5초, 3.4초였다. 첫 응답에서 번호 ②는 공식 답과 같았으나 식을 잘못 읽었고 320토큰 상한에 도달했다. 브라우저의 이미지 첨부·실시간 응답·후속 질문·새 문제 초기화를 확인했다. 빈 첨부·손상 파일·잘못된 문맥을 거절하는 HTTP 점검과 관련 회귀 테스트 7개를 통과했다.
- 실행은 `bash scripts/run_live_demo.sh`, 다른 컴퓨터에서 시연하려면 `--host`에 노트북의 Wi-Fi IPv4 주소를 지정한다. 검증 응답·화면·서버 로그는 `runs/qwen-exam-chat/`에 있다.

## 2026-12-07 KST — 기출 두 줄 지시의 정답 전용 대조군 Val 추가 측정

- 2025학년도 검증 390문항에 동일한 두 줄 지시를 적용했다. 기존 한 줄 지시 Val로 선정한 정답 전용 어댑터(C4 74, SmolVLM 56, VARCO 56, Qwen 74회)는 추가 학습 및 재선정 없이 고정했다. 네 대조군의 새 GPU 추론 1,560건과 기존 정답·풀이 어댑터의 Val 1,560건을 원시 첫 줄에서 재채점했다.
- 정답 전용 → 정답·풀이 순서로 검증 정답 수와 세 과목 평균은 C4 0→0개(0.00→0.00%), SmolVLM 4→3개(0.97→0.72%), VARCO 26→53개(6.56→13.95%), Qwen 88→87개(25.22→24.66%)였다. Val은 답 판정이 확정되면 생성을 멈추므로 풀이의 길이·품질은 이 기록으로 비교하지 않는다. 이 대조 측정은 기존 2026학년도 Test 결과가 나온 뒤 보완했다. [Val 과목별 비교표·예측 파일 해시](results/csat-rationale-20261207/paired-val.csv) · [기존 Test 비교표](results/csat-rationale-20261207/all-models.csv)
- 재현 코드 `b770f7f7d192`, RTX 5070 Laptop GPU, CUDA BF16. 저장소 루트에서 `PYTHONPATH="$PWD/runs/roofline-enabled/external-deps:$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-tools/vlm-python/bin/python -m analysis.csat_paired_val MODEL --output runs/csat-paired-val-repro/MODEL-control-val.json` 실행. 두 곳의 MODEL에 c4, smol, varco 또는 qwen을 사용한다. VARCO 프로세스에는 `HF_HUB_CACHE`를 `runs/roofline-enabled/varco-cache.path`의 현재 고정 모델 캐시 경로로 지정한다.
- 원시 대조군은 `runs/csat-paired-val/<model>-control-val.json`, 정답·풀이의 선정 가중치 예측은 `runs/csat-rationale-20261207/<model>/val/step-<selected>.json`, 콘솔 로그는 `runs/csat-paired-val/evaluation.log`에 저장했다. Qwen 최초 시도에서 CUDA 할당기 NVML 오류가 발생해 유휴 데모의 GPU 캐시를 해제하고 같은 입력과 체크포인트로 재실행했다. 모든 모델의 390문항 ID·분할 해시와 두 조건의 정답 집계를 검증했다. 기출 채점·외부 모델·풀이 관련 CPU 회귀 테스트 10개 통과(`runs/csat-paired-val/cpu-tests.log`).

## 2026-12-07 KST — 발표용 Flask GPU 실시간 추론

- 구현 커밋 `6d7f57af20b5`. 명령 `bash scripts/run_live_demo.sh`, 노트북 브라우저 주소 `http://127.0.0.1:5057/`. 입력 이미지와 질문으로 매 요청 GPU 추론. 생성 중 텍스트 갱신, 완료 후 원문 및 참조 답 표시.
- 자체 C4 CP-5 Full SFT는 `runs/vlm-series-20261128/extra_sft-c4/cp-5-sft-5965b98d398b/cp-5-sft.pt` 사용. 일반 Val 말 사진 질의의 결과는 `Surfing.`, 참조는 `Grooming.`이었다. 한 HTTP 요청에서 생성 5토큰, 가중치 로딩 이후 추론 0.457초.
- Qwen은 고정 Qwen3-VL-2B-Instruct 리비전에 `runs/csat-rationale-20261207/qwen/adapter-74.pt`를 적용. 2026학년도 6월 수학 공통 1번에서 답 ②와 풀이, 61토큰을 0.856초에 생성. 번호가 공식 답과 일치하나 생성 계산식은 잘못됐다. 두 모델 모두 RTX 5070 Laptop GPU에서 원 평가 응답과 재현 일치. 시간은 각 1회 관측값이다.
- 오프라인 환경에서 토크나이저의 Hub 메타데이터 조회 오류를 고정 리비전 로컬 스냅샷 직접 로드로 해결. 브라우저 폼 줄바꿈을 LF로 정규화해 일반 질문 참조 답 표시를 복구. NVML 버전 불일치 경고가 있었으나 PyTorch CUDA BF16 행렬곱과 실제 생성은 모두 성공했다.
- 두 HTTP 스트림, Firefox 버튼 실행 및 결과 표시, 두 모델의 별도 이미지 업로드 추론, 잘못된 이미지 거절 확인. 관련 단위 테스트 7개 통과. 원시 확인 기록·서버 로그·브라우저 캡처는 `runs/live-presentation/`. Google 요약 보고서 5장의 두 화면과 실행 경로를 실제 Flask 시연으로 갱신.

## 2026-12-07 KST — Mini-Motif-VL C4 공동 생성 비교 완료

- C4는 두 조건 모두 390건의 생성이 끝났고 첫 줄에서 유효한 정답을 추출한 문항이 0개였다. 새 어댑터의 출력은 이미지 설명으로 시작했다. 네 모델의 대조군과 공동 생성군에서 얻은 원시 응답 총 3,120건의 ID, 정답과 출력 형식을 재검증했다. [세 과목 비교표](results/csat-rationale-20261207/all-models.csv) · [비교 그림](results/csat-rationale-20261207/all-models.png)
- Mini-Motif-VL C4에서 같은 두 줄 지시문을 주었을 때 답 전용 어댑터와 정답·풀이 어댑터의 세 과목 평균은 각각 0.00%와 0.00%였다. 정답은 0개와 0개, 풀이 출력은 0건과 0건이었다. 문자 2-gram F1은 0.000과 0.000이었다. Test 390문항을 원시 출력에서 재채점했다. 새 정답 0개, 잃은 정답 0개.
- Val 선정 step 74, 학습 359.2초, Val 242.8초, peak 0.943 GiB. 선정 어댑터 SHA-256 `6640f236029038d5641d7e02583e2939505d216701d382bcef45d0864cc5e40a`. [측정 결과](results/csat-rationale-20261207/c4.json). 실행 소스 SHA-256과 일치하는 커밋 `84323d9f5ec2`, 재현 명령 `bash scripts/run_remaining_exam_rationales.sh`, 원시 응답·체크포인트 `runs/csat-rationale-20261207/c4/`.

## 2026-12-07 KST — VARCO-VISION-2.0-1.7B 공동 생성 비교 완료

- VARCO-VISION-2.0-1.7B에서 같은 두 줄 지시문을 주었을 때 답 전용 어댑터와 정답·풀이 어댑터의 세 과목 평균은 각각 6.68%와 13.31%였다. 정답은 25개와 49개, 풀이 출력은 201건과 270건이었다. 문자 2-gram F1은 0.040과 0.055이었다. Test 390문항을 원시 출력에서 재채점했다. 새 정답 26개, 잃은 정답 2개.
- Val 선정 step 74, 학습 1976.7초, Val 5047.8초, peak 5.828 GiB. 선정 어댑터 SHA-256 `0a700aa0d97aa667b009f17c2d48cb1e4e848f6c2c784c551ca4565386b5d0a1`. [측정 결과](results/csat-rationale-20261207/varco.json). 실행 커밋 `e39cc8ae88ca`, 재현 명령 `bash scripts/run_remaining_exam_rationales.sh`, 원시 응답·체크포인트 `runs/csat-rationale-20261207/varco/`.

## 2026-12-07 KST — SmolVLM-256M 공동 생성 비교 완료

- SmolVLM-256M에서 같은 두 줄 지시문을 주었을 때 답 전용 어댑터와 정답·풀이 어댑터의 세 과목 평균은 각각 0.72%와 0.72%였다. 정답은 3개와 3개, 풀이 출력은 13건과 12건이었다. 문자 2-gram F1은 0.000과 0.000이었다. Test 390문항을 원시 출력에서 재채점했다. 새 정답 0개, 잃은 정답 0개.
- Val 선정 step 56, 학습 320.9초, Val 2017.4초, peak 1.065 GiB. 선정 어댑터 SHA-256 `747e7c9f053259fcc0f30592c6d7421e460fc6ac0eb63fa1901508e693d462c1`. [측정 결과](results/csat-rationale-20261207/smol.json). 실행 커밋 `e39cc8ae88ca`, 재현 명령 `bash scripts/run_remaining_exam_rationales.sh`, 원시 응답·체크포인트 `runs/csat-rationale-20261207/smol/`.

## 2026-12-07 KST — 동일 기출 정답·풀이 비교를 기존 전체 모델로 확대

- Qwen 결과와 동일한 ZIP·분할·74회 업데이트·두 줄 지시문·320토큰 상한 및 Val 선정 기준을 SmolVLM, VARCO, Mini-Motif C4에 적용한다. Test에서 각 모델의 기존 답 전용 어댑터와 새 어댑터가 같은 지시문에 응답한다. 각 모델의 기존 베이스·토크나이저와 LoRA 적용 위치를 사용한다.
- 실행 명령 `bash scripts/run_remaining_exam_rationales.sh`. 각 단계의 학습·대조 로그와 원시 예측, optimizer 및 가중치는 `runs/csat-rationale-20261207/{smol,varco,c4}/`, 검증된 보고서는 `results/csat-rationale-20261207/{smol,varco,c4}.json`. C4 Train·Val의 원본 문맥 한도 512에 전체 목표가 들어가는지 확인했다(최장 365·218). 관련 회귀 테스트 10개 통과.

## 2026-12-07 KST — Qwen 정답·풀이 Test 및 대조 평가 완료

- Qwen 공동 생성 모델은 검증에서 74번째 업데이트를 선정했다. Test 390문항의 세 과목 평균 정답률은 23.22%로 78문항을 맞혔다. 같은 정답·풀이 지시문에서 기존 답 전용 어댑터는 23.78%로 80문항을 맞혔다. 공동 생성 학습 후 새 정답 5개, 잃은 정답 7개였다. 풀이가 출력된 문항은 답 전용 어댑터 383개, 공동 생성 어댑터 376개였으며, 정답과 비어 있지 않은 풀이가 함께 나온 문항은 각각 80개와 78개였다. 모델 작성 참조 풀이와의 문자 2-gram F1은 각각 0.058, 0.058이었다. 풀이 논리에 대한 사람 평가는 미실시다.
- 학습 1056.8초, Val 2679.3초, 최대 할당 6.815 GiB. 선정 가중치 `runs/csat-rationale-20261207/qwen/adapter-74.pt`, SHA-256 `5d4ec8ebb3d0c9e78b3c0fd88dde4672a2093c491822b2c98b623650c53cb8ab`. 학습 코드 `1cdea4a06160`, 평가 코드 `fa843621ce12`.
- 학습 실행 후 동일 환경에서 `python -m analysis.csat_rationale`. 두 줄 지시문의 Test 원문은 `runs/csat-rationale-20261207/qwen/{test,control-test}.json`, 대조 평가 로그는 `runs/csat-rationale-20261207/control.log`. [검증·평가](results/csat-rationale-20261207/report.json) · [비교표](results/csat-rationale-20261207/comparison.csv) · [그림](results/csat-rationale-20261207/comparison.png)

## 2026-12-07 KST — Qwen 기출 정답·풀이 공동 생성 시작

- 새 배포 ZIP SHA-256 `18373df2e8368504563a0a3199e62ba7e7d385482365538028af789cd09a4b03`. Train 1,170 · Val 390, 공식 답·허용 답·이미지와 고정 분할을 검증했다. 원본 Qwen 가중치에서 seed 42, 74회, 학습 파라미터 3,211,264개. 새 지도 신호는 EOS 포함 87,929토큰이다. 원본 이미지를 재사용했다.
- 학습 코드 `1cdea4a06160`, 명령은 [공동 생성 실행 절차](docs/csat-domain-adaptation.md)에 기록했다. 원시 학습 로그 `runs/csat-rationale-20261207/qwen/training.log`, 재개 상태 `latest.pt`, 단계별 가중치 `adapter-{step}.pt`는 같은 폴더에 저장한다. 회귀 테스트 10개 통과. 평가 시 학습된 모델과 기존 답 전용 어댑터에 같은 정답·풀이 지시문을 제공한다.

## 2026-12-04 KST — Qwen3-VL-2B-Instruct 기출 LoRA 전후 비교

- 기존 비교표의 선택 후보였던 Qwen도 같은 Train 1,170문항, 1 epoch와 74회 업데이트로 학습했다. 언어 attention Q/K/V/O에 rank 8, alpha 16, dropout 0. 공식 정답과 채팅 EOS를 포함해 2,453 targets, 학습 파라미터 3,211,264개. 고정 모델 revision `89644892e4d85e24eaac8bacfd4f463576704203` 및 원 모델의 이미지 해상도·프로세서를 사용했다.
- 2025학년도 Val 390문항으로 step 74 선정, 검증 CE 5.82342 → 3.41007. 2026학년도 Test 390문항에서 세 과목 평균 정답률 13.89% → 15.73%, 정답 수 49 → 57, 유효 답안 수 168 → 217. 새로 맞힌 문항 15개, 잃은 정답 7개. 원래 세 모델의 저장된 문항별 응답도 동일 채점기로 재검증했다. [원시 결과 요약·해시](results/csat-qwen-20261204/qwen.json) · [8개 조건 비교](results/csat-qwen-20261204/comparison/comparison.csv) · [그래프](results/csat-qwen-20261204/comparison/comparison.png)
- 학습 1009.8초, Val 1681.1초, 합계 0.747 GPU시간, 최대 할당 6.792 GiB. 체크포인트 `runs/csat-external-lora/qwen/adapter-74.pt`, SHA-256 `07c34b5b480179a4e1a6d301808fdc3baa77c8ac0d81facc03dbd8d0bb6880fb`, optimizer·RNG·단계 기록 `runs/csat-external-lora/qwen/latest.pt`. 학습 로그 `runs/csat-external-lora/qwen/training.log` 및 기준선 `runs/csat-external/qwen/{val,test}/`.
- 코드 커밋 `ef3a1fa54c2d`. 재현 명령은 [기출 실험 절차](docs/csat-domain-adaptation.md)의 `evaluation.csat_external --model qwen`, `training.external_exam_lora --model qwen`, `analysis.csat_adaptation --model qwen --output results/csat-qwen-20261204`다. 네이티브 생성은 종료 ID 둘을 허용하며 정답 지도는 토크나이저의 채팅 EOS 하나를 쓴다. 오프라인 모드에서 토크나이저 메타데이터 조회가 실패해 기존 고정 리비전 캐시와 온라인 메타데이터 조회를 사용했다. 관련 테스트 9개 통과.

## 2026-12-03 KST — 기출 적응 전후 비교 완료

- 동일한 Train 1,170문항을 seed 42로 한 차례 학습하고, Val 390문항으로 선정 후 2026학년도 Test 390문항을 비교했다. Mini-Motif-VL은 기존 확정 결과를 재채점했다. SmolVLM·VARCO는 각 기본 모델에 기출 LoRA를 학습했다. 학습량과 선정 규칙은 같고 기본 시각 입력, 토크나이저, 어댑터 파라미터 수는 모델별로 다르다. [6개 조건 비교표](results/csat-matched-lora/comparison.csv) · [과목별 정답률 및 득점률 그림](results/csat-matched-lora/comparison.png)
- VARCO는 Val에서 step 56을 선택했다. Test 정답은 48개에서 47개(국어 23, 수학 1, 영어 독해 23)로, 유효 답안은 180개에서 193개로 변했다. 새로 맞힌 문항은 13개, 기존에 맞혔다가 틀린 문항은 14개였다. 세 과목 평균 정답률은 12.50%에서 13.93%로 변했다. 국어는 168문항 중 10개를 덜 맞혔고, 영어는 84문항 중 8개를 더 맞혔다. 과목마다 같은 비중을 주므로 전체 정답 수가 한 개 줄어도 과목 평균은 올랐다. [74회 업데이트와 검증·Test 실측](results/csat-adapted-20261203/varco.json). 세 모델 모두 단일 seed 측정이다.
- VARCO 학습 커밋 `0966d33230be`, RTX 5070 Laptop, 학습 1948.47초 + Val 2182.62초, 합계 1.148 GPU시간(Test 제외), 최대 할당 5.823 GiB. 학습 파라미터 3,211,264개, 정답·종료 토큰 2,453개. 초기 Val CE 4.76188, 선정 시점 3.73976. 로그 `runs/csat-external-lora/varco/training.log`, 매 업데이트의 optimizer·RNG `runs/csat-external-lora/varco/latest.pt`, 선정 가중치 `runs/csat-external-lora/varco/adapter-56.pt`, SHA-256 `ad8824b332146f31ff6fc5fe74bd04065e90603dfd4b61c07c6c4b43d287f1d5`.
- 실행은 `HF_HUB_CACHE="$(cat runs/roofline-enabled/varco-cache.path)" PYTHONPATH="$PWD/runs/roofline-enabled/external-deps:$PWD" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false .venv-tools/vlm-python/bin/python -u -m training.external_exam_lora --model varco`. 토크나이저 메타데이터 조회를 위해 오프라인 모드를 해제했다. 초기 Val에서 발생한 메모리 부족은 동결 SigLIP의 마지막 encoder 출력만 보관하여 해소했다. 실제 타일 출력이 기본 모델과 원소별로 일치했고 초기 Val의 생성 원문 5개도 재현했다.
- `python -m analysis.csat_adaptation --model varco`로 업데이트·분할·선정 단계·어댑터 해시를 검사하고 5개 Val과 Test의 예측을 재채점했다. `python -m analysis.csat_comparison --plot`으로 세 모델의 전후 Test 6개를 동일한 정답·배점에 대조했다. 관련 테스트 8개 통과.

## 2026-12-03 KST — 기출 동일 예산 비교 · SmolVLM 완료

- 학습·평가 코드 `fe422ceea7b3`. 기존 CP-6와 같은 seed 42, Train 1,170문항 1 epoch, 누적 16, 74회 AdamW 업데이트와 Val 0/19/37/56/74회 선정 규칙을 사용했다. 언어 attention의 Q/K/V/O에 rank 8, alpha 16, dropout 0. 학습 파라미터 921,600개, 모델별 종료 토큰을 포함한 유효 응답 2,453토큰. 원시 로그 `runs/csat-external-lora/smol/console.log`, `latest.pt`에 학습·optimizer·RNG를 보존했다.
- `PYTHONPATH="$PWD/runs/roofline-enabled/external-deps:$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv-tools/vlm-python/bin/python -m training.external_exam_lora --model smol`. Transformers 4.57.3, PyTorch 2.7.1+cu128, RTX 5070 Laptop. 학습 321.3초, Val 614.9초, peak allocated 1.073 GiB. Val 선택 가중치 `runs/csat-external-lora/smol/adapter-56.pt`, SHA-256 `e6698b8c1c21786d8ddeb19ecd10d36a5c1f06ac04b89fc535f5bf8df6e13387`.
- 고정 Test 390문항 정답 3→2, 세 과목 평균 0.68%→0.44%, 유효 16→17. 원래 오류였다가 맞힌 문항 0개, 원래 맞혔다가 틀린 문항 1개. 결과는 형식 준수율과 정답률을 구분해 해석한다. `python -m analysis.csat_adaptation --model smol`로 Val·Test를 문항별 재채점했다. [실측·선정 기록](results/csat-adapted-20261203/smol.json). 관련 테스트 7개 통과. Google 연구계획서의 방법과 기존 세 표에 반영했다.

## 2026-12-03 KST — 원래 Mini-Motif-VL 제출 주제 및 기출 웹 데모

- 기존 C4 기출 LoRA step 74를 해시 대조 후 RTX 5070 Laptop에서 로딩했다. 학습 업데이트 0회. Flask가 제공하는 Val 390문항에서 원본과 사전 고정 교체 이미지로 자유 생성한다. 기반 커밋 `d9f5675da7ca`. 실행 명령·가중치 요구사항과 원인별 후속 대조 실험은 [기출 데모 및 분석](docs/csat-domain-adaptation.md)에 기록했다.
- 원본 추론 3건(객관식 정답·형식 오류·정수형 포함)은 보존된 원문과 일치했고, 교체 2건은 기존 정규화 결과와 일치했다. Firefox에서 실제 입력과 두 추론 버튼을 검증했다. Val 첫 문항의 두 원문 응답은 모두 ‘2번 문항을 풀고 전’이었다. 서버 로그와 브라우저 캡처는 `runs/csat-browser/`에 보존한다.

## 2026-12-02 KST — C4 기출 입력 확대 및 기초 시각 읽기 진단

- RTX 5070 Laptop GPU에서 기출 적응 전 CP-5와 선정된 CP-6(step 74)를 고정했다. 2025학년도 Val 중 지문과 개별 문항 이미지가 구분되는 국어 141개, 영어 15개 전수에서 같은 질문을 비교했다. 지문을 포함한 원래 입력, 문항만 확대, 같은 과목의 다른 문항 확대 순서로 CP-5 정답은 30/35/31개, CP-6은 33/34/31개였다(각 156개). 문항 확대는 지문 제거도 수반한다. CP-6 원래 입력 예측 156개가 기존 객관식 진단과 전부 일치했다.
- 합성 숫자 1–5 읽기와 검은 원 1–5개 세기는 각각 20개 조건 × 다섯 정답으로 균형을 맞췄다. 첫 답 위치의 1–5 logit을 비교했다. 두 체크포인트 모두 숫자 읽기 20/100, 모두 1을 출력했다. 원 세기 원본/교체 정답은 CP-5가 19/20개, CP-6이 19/23개였다(각 100개). 진단 경과 82.82초, optimizer update 0회. 기존 CP-5와 CP-6 파일은 그대로 사용했다. [집계 및 해시](results/csat-20261202/readability-val.json)
- 재현 명령은 `OMP_NUM_THREADS=2 .venv-tools/vlm-python/bin/python -m evaluation.csat_readability --data data-cache/csat-2022-2026 --base runs/vlm-series-20261128/extra_sft-c4/cp-5-sft-5965b98d398b/cp-5-sft.pt --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --run runs/csat-c4-seed42 --rows runs/csat-readability/items.json --output results/csat-20261202/readability-val.json`. 기반 커밋 `9a564a24979c`, 진단 소스 SHA-256은 결과에 기록했다. 표준 출력 `runs/csat-readability/console.log`, CSAT 단위 테스트 3개 통과 `runs/csat-readability/tests.log`.
- 일정 근거(기존 실측)는 C4 Alignment 65분 8초, Joint 95분 33초, Instruction SFT 95분 45초, 추가 Full SFT 35.43분 / LoRA 30.04분, 기출 LoRA와 Val 18.19분, 한 Student의 6,329건 시각 벤치마크 30분 57초다. 224 입력 및 기존 학습 길이·저장 주기가 비슷하다는 조건에서 2K 통제/변경 두 분기의 Full SFT와 각 1회 벤치마크는 약 2시간 13분이다. 데이터 선별·중복 제거·분석 포함 작업 일정은 반나절~하루 추정이다. 기존 전체 Full SFT 체크포인트 한 분기당 약 41 GiB, 체크포인트 볼륨 여유 44 GiB였다. 두 새 분기를 모두 보존할 때 추가 쓰기 공간이 필요하다.

## 2026-12-02 KST — 기출 Val 객관식의 이미지 교체 및 선택지 진단

- 선정된 74회 어댑터에 대해 2025학년도 Val 객관식 전수 351문항을 고정했다. 같은 과목 안에서 seed 42로 서로 다른 이미지와 지문 그룹을 일대일 교체했다. 동일 프롬프트로 원래 자유 생성과 단일 토큰 정답 번호 1–5의 첫 위치 logit 비교를 대조했다. 기존 원본 자유 생성 응답은 고정 6문항에서 다시 생성해 대조했다. [집계와 분포](results/csat-20261202/choice-diagnostic-val.json)
- 자유 생성은 원본 9/351(유효 20), 교체 6/351(유효 17)이었다. 원본의 유효 답안 20개가 모두 4였다. 선택지 채점은 원본 67/351(19.09%), 교체 65/351(18.52%)이었다. 번호가 바뀐 26개 중 원본만 정답인 5개, 교체만 정답인 3개였다(대응 exact McNemar 양측 p=0.727). 5지 균등 추측 기대 정답은 70.2, 항상 4를 택하면 78이다. 이 한 번의 교체 실험에서 원래 이미지의 뚜렷한 정답률 이점은 확인되지 않았다. 이 결과로 언어 사전학습량·해상도·멀티모달 데이터의 개별 효과를 특정할 수 없다.
- 실행은 `OMP_NUM_THREADS=2 .venv-tools/vlm-python/bin/python -m evaluation.csat_choice_diagnostic --data data-cache/csat-2022-2026 --base runs/vlm-series-20261128/extra_sft-c4/cp-5-sft-5965b98d398b/cp-5-sft.pt --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --run runs/csat-c4-seed42 --rows runs/csat-choice-diagnostic/paired.jsonl --output results/csat-20261202/choice-diagnostic-val.json`이다. 로그는 `runs/csat-choice-diagnostic/console.log`다. 모델 가중치 갱신은 0회였다. 진단 코드와 원시 비교 파일의 SHA-256은 결과 JSON에 있다.

## 2026-12-02 KST — CP-6 기출 적응 및 고정 Test 완료

2026학년도 고정 Test 390문항을 동일 이미지·지시문으로 평가했다. 아래 정답 수는 국어 168, 수학 138, 영어 독해 84문항 기준이다. [문항별 재채점과 출력 진단 요약](results/csat-20261202/cp6-test.json) · [비교표](results/csat-20261202/comparison.csv) · [그림](results/csat-20261202/comparison.png)

| 모델 | 국어 | 수학 | 영어 | 정답/390 | 과목 평균 (%) | 유효/390 | 형식 오류 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C4 CP-5 | 0 | 0 | 0 | 0 | 0.00 | 9 | 381 |
| C4 + 기출 LoRA | 2 | 0 | 3 | 5 | 1.59 | 20 | 370 |
| SmolVLM-256M | 1 | 2 | 0 | 3 | 0.68 | 16 | 374 |
| VARCO-VISION-2.0-1.7B | 33 | 0 | 15 | 48 | 12.50 | 180 | 210 |

- CP-5 체크포인트 볼륨을 다시 마운트한 뒤 Pilot에서 마스크·기울기·추론을 확인했다. 학습 코드 커밋은 `8507506f2eb8`이다. Train 1,170문항·1 epoch·유효 응답 2,347토큰을 학습했다. 과목 평균 Val 정답률이 0.595%에서 2.579%가 됐고 74회를 선정했다. 학습 358.57초, 검증 733.00초, 합계 0.3032 GPU시간, 최대 할당 VRAM 0.804 GiB였다. 선정 상태의 SHA-256은 `1c045000f33743445d9b1599e12d73c6cae311214d28be4a9a2d52b90cd43bfa`다.
- 기출 Test에서 적응 전의 유효 응답 9개와 적응 후의 20개는 모두 4였다. 적응 후 정답 5개는 국어 2개, 영어 3개였고 수학 정답은 0개였다. 사후 진단으로 모든 문항에 4를 대입하면 공식 인정 답안 75개와 일치한다. 적응 후 형식 오류 370건 가운데 31건에서 정확히 ‘4번 문항을 풀고 전’이라는 문자열이 생성됐다. 정답 수 증가는 이미지 판독이나 추론 개선의 독립적 증거가 되지 않는다.
- 재현 명령은 [고정 데이터와 전체 실행 절차](docs/csat-domain-adaptation.md)의 `python -m training.exam_sft pilot|train|test`(각각 실행), `python -m evaluation.csat_external`, `python -m evaluation.csat`, `python -m analysis.csat_comparison --plot`이다. Student 원본은 `runs/csat-c4-seed42/{pilot.json,latest.pt,selection.json,val/,test/}`, 실행 로그는 `runs/roofline-enabled/csat-series.log`, 외부 원본·로그는 `runs/csat-external/{smol,varco}/test/`다. Test 예측의 문항 ID와 공식 정답·배점을 고정 분할과 대조해 수치를 재계산했다.

## 2026-12-02 KST — CP-6 공개 VLM의 기출 Val 실측

2025학년도 Val 390문항을 같은 원본 이미지·프롬프트와 고정된 채점기로 평가했다. 분할 해시와 문항 순서를 확인하고 문항별 결과로 점수를 재계산했다. [모델 커밋·환경·실측·근거 파일 해시](results/csat-20261202/external-val.json)

| 외부 모델 | 정답/390 | 국어 (168) | 수학 (138) | 영어 독해 (84) | 과목 평균 정답률 | 유효 답안 | 형식 오류 | 문맥 초과 / 추론 오류 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolVLM-256M-Instruct | 2 | 1 | 1 | 0 | 0.44% | 13 | 377 | 0 / 0 |
| VARCO-VISION-2.0-1.7B | 36 | 29 | 0 | 7 | 8.53% | 175 | 215 | 0 / 0 |

- 재현용 모델·데이터 설정 커밋은 PR #67의 병합 커밋 `21f368efd77a`다. Transformers 4.57.3, PyTorch 2.7.1+cu128, BF16, greedy, 최대 8개 토큰을 사용했다. 모델별 명령은 `python -m evaluation.csat_external --root data-cache/csat-2022-2026 --model $MODEL --split val --output runs/csat-external/$MODEL/val`, 채점은 `python -m evaluation.csat --gold data-cache/csat-2022-2026/dataset/val.jsonl --predictions runs/csat-external/$MODEL/val/predictions.jsonl --output runs/csat-external/$MODEL/val/scores`다. 로그는 각 출력 경로의 `console.log`에 있다.
- VARCO는 오프라인 초기화에서 토크나이저 메타데이터를 읽지 못했다. 예측 0건을 확인한 뒤 같은 revision·설정·출력 디렉터리로 온라인 초기화를 허용해 재개했다. 평가 설정은 동일하다.
- CP-5가 저장된 체크포인트 볼륨이 재부팅 직후 마운트 해제된 상태를 확인했다. 같은 세션에서 볼륨이 연결되면 `mini-motif-csat-20261202.service`가 Pilot, 기출 LoRA Train·Val 선정, Student 및 외부 모델 Test 순서로 진행한다. 진행 로그는 `runs/roofline-enabled/csat-series.log`, Student 체크포인트와 지표는 `runs/csat-c4-seed42/`에 기록한다.

## 2026-12-02 KST — B0·C4 하드웨어 Roofline 실측

- 드라이버 595.99.02에서 일반 사용자 카운터 접근을 활성화한 후 CUPTI 13.2가 9,184바이트의 가용 카운터 이미지를 읽었다. 아래의 권한 오류는 재부팅 전 진단 기록이다. [권한 재검사](results/final-evaluation/roofline-counter-access-enabled.json)
- Nsight Compute 2026.1.1의 `dram__bytes_op_read.sum`과 `dram__bytes_op_write.sum`을 사용했다. 배치 16, seed 42, BF16 autocast, FlashAttention, 캐시와 클록 제어 해제 상태에서 연산마다 20회 예열 후 별도 1회 수집했다. B0·C4 10개 연산 모두 기존 CUPTI 추적과 커널 호출 수가 일치했다. 행렬곱 FLOP 수와 기존 CUDA event 100회 중앙값으로 Attention·FFN 6개 점을 계산했다. mapping·residual의 DRAM 전송량도 기록했다. DRAM은 캐시 적중 후 장치 외부로 나간 트래픽이며 실측 기준선은 128 MiB 복사 318.80 GB/s, BF16 4096 정방 GEMM 44.21 TFLOP/s다.
- L8 FFN의 읽기+쓰기는 B0 15,949,056 B, C4 219,063,296 B였다. 산술 집약도는 각각 463.90, 33.77 FLOP/B, 처리량은 21.74, 8.10 TFLOP/s였다. [연산별 실측과 커널 카운터](results/final-evaluation/operator-roofline.json) · [Roofline 그림](results/final-evaluation/operator-roofline.png)
- 재현 명령은 `OMP_NUM_THREADS=2 .venv-tools/vlm-python/bin/python -m analysis.roofline_collect --ncu runs/roofline-enabled/local/opt/nvidia/nsight-compute/2026.1.1/ncu --raw runs/roofline-enabled/dram --output results/final-evaluation/operator-roofline.json` 및 `.venv-tools/vlm-python/bin/python -m analysis.plot_operator_roofline --source results/final-evaluation/operator-roofline.json --output results/final-evaluation/operator-roofline.png`이다. 원본 Nsight CSV와 콘솔은 `runs/roofline-enabled/dram/`, `runs/roofline-enabled/collect.log`에 있다. 프로브 소스 SHA-256은 실측 JSON에 기록했다.

## 2026-12-02 KST — CP-6 기출 문항 데이터 구축 및 실행 코드 검증

- 기존 농산물 주문안의 품목 표준명과 거래 단위는 거래 맥락에 따른 개별 검수가 필요했다. 선택 확장 대상을 평가원 기출로 변경하고, 공식 정답과 배점으로 국어·수학·영어 독해를 각각 채점하도록 했다. [변경 근거 및 실행 절차](docs/csat-domain-adaptation.md)
- 2022~2026학년도 평가원 6월·9월 모의평가와 본수능 15회에서 1,950문항을 구성했다. Train 1,170, Val 390, Test 390이다. 실제 ZIP의 SHA-256과 이미지 2,114개의 해시·크기를 검증했다. 분할 간 동일 이미지 해시, 문항 ID 및 지문 그룹의 교집합은 각각 0건이다. [회차와 EBSi 원문](data/manifests/csat_sessions.csv)
- C4 CP-5 Full SFT 기반 LoRA 학습·재개, Val 선정 및 별도 Test 실행, 외부 VLM 추론, 공통 채점과 과목별 비교표·그래프 생성을 구현했다. 고정 학습량은 1 epoch / 74 업데이트이며 실험 점수는 GPU 실행 후 기록한다.
- 실제 Train 문항 이미지 한 장으로 무작위 초기화한 같은 전체 C4 구조의 CPU FP32 forward/backward를 실행했다. LoRA 파라미터 466,944개에 해당하는 텐서 120개의 기울기가 모두 유한했고 동결 가중치의 gradient는 없었다. 구조 검증에는 테스트용 토크나이저를 사용했다. CPU에서 재개 전후 가중치 일치, Test 선택 잠금 및 오류 응답 분모 유지도 검증했다. 실제 CP-5·SuperBPE로 수행하는 RTX 5070 Pilot, 본학습 및 각 모델의 점수·비용은 미측정이다.

## 2026-12-02 KST — 여섯 시점의 Vision 표현·FFN·Landscape 후처리

- [요청 PR #65](https://github.com/DoMaBaem/Mini-Motif-VL/pull/65)를 `8d591a3e7345d7aa571733889728bc329ff4408f`에 병합했다. B0/A1/F2/R1/R2 30개 체크포인트의 기존 표현 진단과 세 모델의 18개 loss 단면을 사용했다. 추가 학습·GPU forward 없이 CSV/JSON 및 원래 체크포인트·고정 VAL의 provenance를 검증했다.
- 본학습 18,750 step에서 B0/F2의 8층 FFN gate stable rank는 22.5304/44.7252, spectral entropy는 5.3809/5.6383 nat였다. B0와 A1의 최종 Global attention entropy는 B0 MHA 0.6324, A1 signal 0.7162, noise 0.8049, 절댓값 차분 0.7972였다. Landscape의 최종 격자 내 최대−최소 CE는 B0 0.15723, R1 0.18126, R2 0.13248이었다.
- Google 계획서 §2.7과 §3.1–3.7을 보완했다. §3.5의 B0 분류 forward 비용을 Pilot 8.30 ms에서 18,750 step 중앙값 9.04 ms로 정정하고 13종의 p50/p95와 할당/예약 메모리를 같은 조건으로 통일했다. CUPTI 커널 시간은 기존 실측을 유지하고 권한 오류 35로 DRAM bytes·AI는 N/A다.
- 새 PNG/PDF 4쌍과 수치표, 기존 결과 대조 및 해석은 [분석 보완 보고서](results/analysis-followup-20261202/README.md)에 있다. 실행 명령은 `.venv/bin/python -m analysis.representation_trajectory`, `.venv/bin/python -m analysis.ffn_spectra_followup`, `OMP_NUM_THREADS=2 .venv-tools/vlm-python/bin/python -m analysis.landscape_trajectory --verify-checkpoints`, `python3 -m analysis.vision_cost_summary`이다. 원시 진단은 `results/vision-full-20261128/diagnostics/`, 로그·원본 가중치는 각 JSON의 run/checkpoint 위치와 `runs/vision-full-20261128-diagnostics/`에 있다.

## 2026-12-02 KST — C4 표현·커널 시간 추가 실측과 계획서 결과 보완

- C4의 분류 본학습 18,750번째 가중치로 06:58:46~06:58:52 KST에 고정 VAL 256장을 분석했다. 기존 대표 모델과 표본 ID가 일치했다. 8층 Q stable rank 24.984567, hidden stable rank 1.804770, spectral entropy 1.641254 nat(정규화 0.310955), effective rank 5.423059였다. Global Attention 정규화 entropy는 signal 0.713418, noise 0.832923, 절대 차분 0.805581이었다. 네 스트림 평균 출력 RMS는 6.196341, 이상치는 41/19,267,584개였다. [층별 측정값](results/vision-full-20261128/diagnostics/c4-final/summary.json)
- 실행 명령은 `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 bash scripts/run_logged.sh c4-final-representations .venv/bin/python -m analysis.vision_representations --checkpoint runs/c4-full-20261128T001549Z-45f517c8/cp-1-vision-c4.pt --output results/vision-full-20261128/diagnostics/c4-final`이다. 실행 기반 커밋 `0bc61ccae9b4e67f992edb5e8d065b009118c254`. 로그 `runs/c4-final-representations-console-2gvu3YB9/console.log`. GPU 분석에 사용한 B0와 C4 가중치 해시 및 코드 해시는 [커널 실측 JSON](results/final-evaluation/kernel-activity.json)에 기록했다.
- RTX 5070 Laptop GPU에서 최종 B0·C4의 BF16 연산을 배치 16, 224 입력, 준비 20회·측정 100회로 추적했다. 10개 모델·연산 조합에서 누락된 커널 기록은 0건이었다. L8 FFN의 커널 지속 시간 합은 회당 B0 319.06 µs, C4 904.75 µs였다. 각 연산에서 시간을 합한 뒤 커널 종류별로 집계한 결과, B0 FFN에서는 GEMM 94.66%, C4 FFN에서는 원소별 연산 68.27%였다. GPU 커널 지속 시간의 합과 별도 실측한 CUDA event 기반 연산 지연 시간 중앙값을 구분했다. [커널 비중](results/final-evaluation/kernel-time-shares.png) · [연산 중앙값](results/final-evaluation/operator-latency.png)
- 기존 CUPTI 12.8은 초기화 오류 2(INVALID_DEVICE)를 반환했다. 격리한 CUPTI 13.2.86은 커널 타임스탬프를 수집했으나 DRAM 카운터 데이터 읽기는 오류 35(INSUFFICIENT_PRIVILEGES)였다. 당시 드라이버 설정은 RmProfilingAdminOnly=1이며 일반 계정에 CAP_SYS_ADMIN은 없었다. 따라서 DRAM bytes, 산술 집약도(FLOP/byte), 해당 Roofline 측정점은 N/A이다. [두 버전의 권한 점검](results/final-evaluation/roofline-counter-access.json)
- 재현용 격리 경로는 `r="$PWD/runs/roofline-audit-20261202"`이다. 이 실행은 공식 wheel의 `nvidia-cuda-cupti==13.2.86` 라이브러리를 `$r/nvidia/cu13/lib`에, `cupti-python==13.2.0`, `cuda-bindings==13.2.0`, `cuda-pathfinder==1.9.1`을 `$r/binding`에 두었다. 추적 명령은 `PYTHONPATH="$r/binding:$PWD" LD_LIBRARY_PATH="$r/nvidia/cu13/lib" OMP_NUM_THREADS=2 .venv-tools/vlm-python/bin/python -m analysis.kernel_activity --library "$r/nvidia/cu13/lib/libcupti.so.13"`, 그래프는 `.venv-tools/vlm-python/bin/python -m analysis.plot_kernel_activity`, 장치 접근 점검은 `python3 -m analysis.counter_availability --libraries .venv/lib/python3.12/site-packages/nvidia/cuda_cupti/lib/libcupti.so.12 "$r/nvidia/cu13/lib/libcupti.so.13"`이다. 콘솔·카운터 진단은 `runs/roofline-audit-20261202/`에 있다.
- 13개 Vision 모델의 원시 검증 로그에서 두 목표 CE 도달량 26개를 대조했다. C4가 CE 4.00에 도달한 시점은 5,880,000 patch tokens로 B0의 8,821,568보다 33.35% 적었다. 재현 명령은 `.venv/bin/python -m analysis.vision_token_efficiency --summary results/vision-full-20261128/curves/all-summary.csv --output results/vision-full-20261128/curves/tokens-at-loss.png`, 연산 시간 그래프는 `.venv/bin/python -m analysis.operator_latency_figure`이다. [토큰 효율 그림](results/vision-full-20261128/curves/tokens-at-loss.png)
- 연구계획서 3장에 Vision 학습 곡선·도달 토큰·표현·국소 Loss Landscape·커널 그래프, 최종 후보의 지표, Alignment 세 후보의 점수, 과제별 내부 Test CE, 고정 입력 추론 비용 및 토크나이저별 처리량을 반영했다.

## 2026-12-01 07:57 KST — 최종 평가·데모·제출 자료 생성 완료

- 07:56:27 KST에 최종 평가가 종료 코드 0으로 끝났다. ImageNet-100 고정 Test 5,000장의 Top-1은 C4 35.30%, B0 30.36%, DeiT-S/16 27.92%였다. 200M Decoder의 내부 Test 500,000 targets에서 CE는 4.733901이었다. 언어 외부 평가 6,361건을 기록했다. KMMLU 45과목 1,800문항의 과목 평균 정확도는 17.28%였다. [Vision Test](results/final-report/vision-test.csv) · [언어 벤치마크](results/final-report/language-benchmarks.csv)
- 같은 내부 VLM Test에서 Joint, Instruction SFT, Full SFT, LoRA의 CE는 각각 3.815502, 3.710998, 3.707227, 3.710982였다. 사전에 고정한 공통 VAL CE로 선정한 Full SFT는 동일한 106,463 응답 토큰에서 LoRA보다 Test CE가 0.003755 낮았다. 단일 seed의 관측 차이다. [단계별 내부 Test](results/final-report/post-training.csv) · [분기별 성능과 비용](results/final-report/cp5-comparison.csv)
- 외부 시각 벤치마크는 5개 모델에서 각각 6,329개 추론 행을 확인했다. Full SFT와 LoRA의 점수(%)는 TextVQA consensus 6.33 / 6.30, DocVQA ANLS 2.76 / 2.73, K-MMBench CircularEval 1.46 / 1.37이었다. K-MMBench는 회전 입력 4,329행을 1,164개 문항 그룹으로 채점했다. Full SFT에서 3,945행은 유효 선택지를 추출할 수 없었고 28행은 문맥 길이를 초과했다. [모델별 점수 및 실패 수](results/final-report/visual-benchmarks.csv)
- 관측기 이벤트 `final-evaluation-22b3ed2e3b936cbd`를 로컬 outbox, VAL 선정 기록, 실제 Full SFT 가중치 SHA-256 `22b3ed2e3b936cbd2876aacec3d5d655e6ad55120197d12a46aff6f49d0f5b93`과 대조했다. 고정 VAL의 여섯 과제에서 한 개씩 선정한 이미지 ID와 생성 응답이 두 데모 파일에서 일치했다. 한국어·영어 캡션에는 반복이 있고 문자 인식에도 오답이 있다. [실제 데모 응답 6건](results/final-report/demo.json) · [입력·산출물 해시](results/final-report/provenance.json)
- 실행 진입점 `bash scripts/run_cp5_and_evaluation.sh`, 평가 명령 `.venv-tools/vlm-python/bin/python scripts/run_final_evaluation.py --data data-cache/multimodal`, 집계 명령 `.venv-tools/vlm-python/bin/python -m analysis.final_report --data data-cache/multimodal`. 소스 스냅샷 `dc7546bac3312cee5724e58346ed3b9b40ee931f`. 로그 `runs/final-evaluation-latest.log`, `runs/final-report-latest.log`, 원시 생성·채점 DB `results/final-evaluation/`. 선정 가중치 `runs/vlm-series-20261128/extra_sft-c4/cp-5-sft-5965b98d398b/cp-5-sft.pt`.
- 12월 1일 내부 목표일에 모델 번들 `runs/vlm-series-20261128/submission/student-demo/`, 소스 ZIP `runs/submission/Mini-Motif-VL-source-dc7546bac331.zip`, 13장 발표 자료와 5분 영상 `runs/submission/Mini-Motif-VL-final.{pptx,mp4}`을 생성했다. ZIP·PPTX 무결성 검사 및 번들 manifest의 개별 파일 SHA-256 대조 통과. 영상 SHA-256 `b91656f54a58448fd6453ca4b61a4f8c9e1f15a0c79cab01bd9a1b2339c3dd56`. 서비스 `mini-motif-final-20261201` 종료 결과 success. 과제 제출 기한은 12월 9일 23:55 KST다.

## 2026-12-01 05:00 KST — C4 LoRA SFT 완료 및 데모 모델 선정

- Decoder 12층의 GDLA 투영 60곳에서 rank 8, alpha 16, dropout 0으로 학습했다. 실제 가중치 SHA-256, 부모 모델, 원천 문답 및 순서, 응답 마스크가 반영된 노출 순서, LR 일정, 마지막 VAL과 저장 기록을 대조했다. 두 분기는 동일한 Instruction SFT 모델에서 각각 2,000문항·106,463 유효 응답 토큰·125회 업데이트를 완료했다. [분기 비교](results/vlm-20261128/cp5-comparison.json)
- 공통 VAL 1,000문항(21,675 유효 토큰)에서 LoRA의 최종 task CE는 3.603230, auxiliary loss는 0.00164862였다. 시작 모델(3.603278) 대비 0.000048 감소했고 Full SFT(3.599545)보다 0.003685 높았다. 동일 VAL에서 Joint, Instruction SFT, Full SFT, LoRA SFT 중 최저 CE를 기록한 Full SFT를 데모 모델로 선정했다. [LoRA 과제별 결과](results/vlm-20261128/lora-c4.json) · [학습 곡선](results/vlm-20261128/curves/lora-c4/loss.png) · [데모 선정 기록](results/vlm-20261128/demo-selection.json)
- 첫 업데이트 시작부터 마지막 저장까지 30분 02.50초(0.500693 GPU h), 업데이트에 쓴 시간은 618.41초(응답 172.16 tokens/s)였다. 검증과 저장은 각 20회였다. 최대 VRAM은 할당 0.963 GiB, 예약 1.770 GiB였다. 학습 파라미터 466,944개, 병합 후 추론 파라미터 179,585,128개, 추론용 가중치·버퍼 685.06 MiB. Full SFT는 같은 기준으로 0.590458 GPU h, 119.40 tokens/s, 최대 할당 VRAM 3.444 GiB였다.
- 학습 커밋 `ae738fb50bf0d79422bfc4b2def7b3889cbe1435`, 진입점 `bash scripts/run_cp5_and_evaluation.sh`. 학습 명령 `.venv-tools/vlm-python/bin/python -m training.multimodal --stage lora --data data-cache/multimodal --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --runs runs/vlm-series-20261128/lora-c4 --parent runs/vlm-series-20261128/sft-c4/cp-4-4d78e154b80c/cp-4.pt`. 콘솔 `runs/lora-c4-console-Bg7EObzR/console.log`, 실행 폴더 `runs/vlm-series-20261128/lora-c4/cp-5-lora-a1e1c1dac395/`. 원시 로그 `metrics.jsonl`, 최종 파일 `cp-5-lora.pt`, SHA-256 `58bc2a836aea672a0e024d8df3fe244675b99e0ea4ac1b32338b13e03fda3dce`. 최종 평가 대기열은 05:01 KST에 내부 Vision Test에 진입했다.

## 2026-12-01 04:29 KST — C4 Full SFT 1 epoch 완료

- 같은 C4 Instruction SFT 모델에서 179,585,128개 파라미터를 전체 미세조정했다. 고정 원천 문답 2,000건을 각각 한 번 학습해 응답 106,463 targets, 125회 업데이트를 완료했다. 학습 순서·토큰 수와 부모 가중치가 사전 검증값과 일치했다. [Full SFT 결과](results/vlm-20261128/extra_sft-c4.json) · [구간별 CE](results/vlm-20261128/curves/extra_sft-c4/interval-ce.csv) · [학습 곡선](results/vlm-20261128/curves/extra_sft-c4/loss.png)
- 공통 내부 VAL 1,000문항(유효 정답 21,675토큰)의 최종 task CE는 3.599545, auxiliary loss는 0.00165053이다. 시작 모델의 CE 3.603278보다 0.003733 낮았다. 한국어 VQA는 3.331204에서 3.321461로, DocVQA는 4.072908에서 4.063129로 낮아졌다. 나머지 네 과제의 CE는 소폭 상승했다. [시작 모델의 과제별 결과](results/vlm-20261128/sft-c4.json)
- 첫 업데이트 시작부터 마지막 저장까지 03:54:32~04:29:58 KST, 35분 25.65초(0.590458 GPU h)였다. 검증과 저장은 각 20회였다. 업데이트에 쓴 시간은 891.62초(평균 7.133초/update, 응답 119.40 tokens/s), 최대 VRAM은 할당 3.444 GiB, 예약 3.865 GiB였다. 추론에 쓰이는 고유 가중치·버퍼는 718,340,864바이트(685.06 MiB)였다.
- 학습 커밋 `89aaebd6c348ecf5182e80ee0f81d532b4b79fb2`, 진입점 `bash scripts/run_cp5_full.sh`. 실제 명령은 `.venv-tools/vlm-python/bin/python -m training.multimodal --stage extra_sft --data data-cache/multimodal --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --runs runs/vlm-series-20261128/extra_sft-c4 --parent runs/vlm-series-20261128/sft-c4/cp-4-4d78e154b80c/cp-4.pt`이다. 콘솔 `runs/extra_sft-c4-console-sJ8t79un/console.log`, 실행 폴더 `runs/vlm-series-20261128/extra_sft-c4/cp-5-sft-5965b98d398b/`. 해당 폴더의 원시 로그는 `metrics.jsonl`, 최종 파일은 `cp-5-sft.pt`이며 실제 SHA-256은 `22b3ed2e3b936cbd2876aacec3d5d655e6ad55120197d12a46aff6f49d0f5b93`이다.
- 후속 대기열이 동일한 Instruction SFT 부모에서 rank 8 LoRA를 시작했다. 04:31:19 KST에 실제 7/125회 업데이트, 6,288 targets를 확인했다. 실행 로그 `runs/vlm-series-20261128/lora-c4/cp-5-lora-a1e1c1dac395/metrics.jsonl`. 두 분기의 최종 비교는 LoRA의 마지막 VAL 측정 후 수행한다.

## 2026-12-01 03:57 KST — Full SFT 학습 시작 및 LoRA 설정 확정

- RTX 5070 Laptop GPU에서 `bash scripts/run_cp5_full.sh`를 실행했다. 학습 코드 `89aaebd6c348ecf5182e80ee0f81d532b4b79fb2`, 서비스 `mini-motif-cp5-full-20261201`. 03:57:02 KST에 실제 12/125회 업데이트와 응답 10,284/106,463 targets를 확인했다. 7번째 업데이트의 중간 VAL CE는 3.603942였고 저장까지 완료했다. 최종 성능은 각 분기의 마지막 VAL에서 비교한다.
- Full 콘솔은 `runs/extra_sft-c4-latest.log`, 원시 로그·중간 저장은 `runs/vlm-series-20261128/extra_sft-c4/cp-5-sft-5965b98d398b/`에 있다. 두 분기는 동일한 C4 Instruction SFT 가중치에서 독립적으로 시작한다.
- 사용자 승인으로 LoRA를 rank 8, alpha 16, dropout 0으로 확정했다. Decoder 12층 각각의 q_down, q_up, kv_down, kv_up, out에 적용하고 기반 가중치와 routing bias를 고정한다. 03:56:58 KST에 `mini-motif-final-20261201` 서비스에서 `bash scripts/run_cp5_and_evaluation.sh`를 실행했다. Full SFT 종료 후 같은 결과를 재사용해 LoRA, 공통 평가, 데모와 제출 자료 생성을 이어간다. 설정·분기·원천 데이터 CPU 테스트 8개가 통과했다.

## 2026-12-01 KST — CP-5 원천 문답 검증 및 두 학습 방식 구현

- 완료한 마지막 학습은 C4 CP-4 Instruction SFT다. 공통 VAL 1,000문항의 CE는 3.603278이었다. 두 CP-5 분기의 부모는 `runs/vlm-series-20261128/sft-c4/cp-4-4d78e154b80c/cp-4.pt`이며 SHA-256은 `2038118b3db0b3db886f48b713ee9d5e06915a9dd09aaa25dcbf6db3e1557c06`이다. [CP-4 측정 기록](results/vlm-20261128/sft-c4.json)
- 원천 문답을 고유 이미지 그룹 2,000개에서 확정했다. 한국어 VQA 1,400건, 영어 VQA·TextVQA·DocVQA 각 200건이다. 응답과 EOS는 과제별 102,940 / 767 / 1,138 / 1,618개, 합계 106,463개다. 두 학습 로더에서 Seed 42의 표본 순서와 표본별 유효 토큰 수가 일치했다. 분기당 한 번씩 전체를 순회해 125회 업데이트한다. [원천 데이터 감사](results/cp5-source.json)
- 생성·검증 명령은 `.venv-tools/vlm-python/bin/python -m data.cp5_source --data data-cache/multimodal`과 같은 명령에 `--verify`를 붙인 것이다. 실제 manifest는 `data-cache/multimodal/cp5-source.jsonl`, SHA-256은 `1b3b87dc9a91df1376f56914fec47dce697ef7c847f062ae51ddd1ae1b478e3e`다. 로그는 `runs/cp5-source-preparation.log`, `runs/cp5-source-verification.log`다.
- CP-4 기준 Full SFT는 179,585,128개를 학습한다. LoRA 제안값인 rank 8, alpha 16, dropout 0을 GDLA 60개 투영층에 적용하면 466,944개를 학습한다. 이 수치는 파라미터 수다. 분기별 VAL·Test, 소요시간, VRAM은 본학습과 평가 후 기입한다. 이 입력 검증 시점에는 두 분기 모두 시작 전이었다. [설정](configs/multimodal/stages.json)
- Full SFT 진입점은 `bash scripts/run_cp5_full.sh`, 두 분기 및 최종 평가 진입점은 `bash scripts/run_cp5_and_evaluation.sh`다. 두 분기는 동일한 CP-4에서 개별 학습 이력을 만든다. 실행 시 로그는 `runs/vlm-series-20261128/{extra_sft,lora}-c4/`에 기록된다. [실행 안내](README.md#cp-5-full-sft와-lora-sft)
- `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv-tools/vlm-python/bin/python -m unittest discover -s tests -v`에서 107개 중 102개 통과, 5개 환경 조건으로 생략했다. 이 중 고정 SuperBPE fork 전용 1개는 전용 환경에서 통과했다. 원천 QA 동등성, 두 분기의 중단·재개, LoRA 동결·병합, 최종 보고·데모 경로를 검증했다. 전체 로그는 `runs/cp5-method-change/unittest-cpu.log`, `runs/cp5-method-change/unittest-superbpe.log`다.
- 원천 데이터 감사와 두 학습 분기 구현의 검증 버전은 `8d0e0d53da6fd1c46493c6a59df539ceecc5bac9`다. [구현 PR #58](https://github.com/DoMaBaem/Mini-Motif-VL/pull/58)

## 2026-11-29 17:41 KST — CP-1 진행, Alignment 입력 점검 및 후속 결과 보존

- CP-1은 step 21,394, 174,787,574 / 200,000,000 targets까지 학습했다. 170M 고정 VAL task CE는 4.727549이다. CP-0 저장부터 170M 검증까지 실제 29시간 19분, 최근 세 10M 구간은 6,204 / 6,213 / 6,257초였다. 중앙값을 적용한 200M 검증 예상은 11월 29일 22:00 KST다. Alignment부터 최종 평가까지의 실측 시간은 해당 단계에서 추가한다. 연구계획서의 GPU 예산 표에 경과시간과 예상의 기준을 반영했다.
- 학습 명령은 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`, 학습 소스는 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`이다. 누적 로그 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`. 10M·20M·50M·75M·100M·150M 체크포인트 6개의 실제 파일 해시가 저장 로그와 일치했다. [정기 검증표](results/language-validation-200m.csv). `.venv/bin/python -m analysis.language_milestone --watch 45`가 180M부터 새 VAL을 수집한다. 재개 시 이전 측정과 원시 로그 출처도 보존한다.
- 200M 직후 Alignment에서 사용할 실제 SuperBPE(32,768 어휘), C4·G*·B0의 18,750-step 체크포인트 및 입력 검증서를 확인했다. [후보 선정](results/vision-full-20261128/selection-finalists.json). 공통 Train 20,000개·응답 253,497 targets, Caption VAL 500개·6,378 targets이며 Train/VAL 간 ID·이미지 중복은 0이었다. 다음 명령 `bash scripts/run_alignment_to_teacher.sh`. 체크포인트 볼륨 가용 221 GiB, 남은 CP-1과 VLM 단계의 중간 저장분을 포함한 가중치·optimizer 예상 용량은 202–204 GiB다.
- 실제 170M까지의 수치와 13개 Vision 본학습 결과로 `runs/submission/Mini-Motif-VL-progress.pptx`와 `runs/submission/Mini-Motif-VL-progress.mp4`를 생성했다. 진행 영상은 7장, 1920×1080, 145.88초이며 한국어 오디오와 자막을 확인하고 영상 전체를 디코딩했다. 발표 명령은 `scripts/build_presentation.py --mode progress`, `scripts/build_presentation_video.py --mode progress`; 근거 해시는 `runs/submission/progress-slides/slides.json`, 영상 해시는 `runs/submission/Mini-Motif-VL-progress.video.json`에 있다. Python 실행 환경은 README에 기록했다. 기존 `382c0ffd1707` 소스의 ZIP 264개 파일을 Git 트리와 대조했다. 최종 결과 대기열에 결과표·그래프·모델 카드·소스 및 실제 VAL 데모를 포함하는 제출 발표자료 생성을 연결했다.
- 최종 평가 후 `scripts/package_demo.py`가 선정 모델의 추론용 safetensors·설정·토크나이저를 `runs/vlm-series-20261128/submission/student-demo/`에 저장한다. 같은 폴더의 모델 카드는 최종 평가와 동일한 체크포인트인지 검증한 후 작성한다. CPU 시험 모델로 폴더 이동 후 가중치와 생성 응답이 정확히 일치했다. 실제 진행 발표자료의 저장소 사본은 [170M 진행 발표](results/progress-170m.pptx)다. 최종 영상 길이는 시험 입력으로 300.00초·7,500프레임을 검증했다. 시험 로그 `runs/submission-build-check/final-video-duration-fixture.log`.
- 호스트의 `mini-motif-project-followup.service`는 실제 LM 검증, 첫 C4 50 updates, 단계 완료, 검수 요청 또는 서비스 오류가 관측되면 기존 대화에 후속 확인을 예약한다. 설치 시점에는 첫 신규 이벤트 대기 중이었다. 전송 상태는 `journalctl --user -u mini-motif-project-followup`, 로컬 측정 수집은 `journalctl --user -u mini-motif-cp1-milestones`에서 확인한다.
- `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv-tools/vlm-python/bin/python -m unittest discover -s tests -v`는 91개 중 87개 통과, 4개 환경 의존 skip. 고정 SuperBPE fork와 그래픽 세션에서 같은 테스트 2개를 추가 통과해 고유 테스트 89개 통과를 확인했다. CUDA 전용 2개는 진행 중인 CP-1이 GPU를 사용해 이번 점검에서 생략했다. 전체 로그 `runs/submission-build-check/final-cpu-tests.log`, `runs/submission-build-check/superbpe-test.log`, `runs/mm-protocol-audit-20261129/human-review-ui.log`. 최종 결과표 검증에는 K-MMBench 원 질문 1,164개와 회전 4,329행의 구분, KMMLU 45분야 macro 평균, CP-5 유효 예산과 질문 노출 차이, 재개 전후 소요시간이 포함된다. 확인에 사용한 도구의 소스 커밋은 `371f9702449420feca65ae4dc4762be7de67dc35`이다.

## 2026-11-29 17:12 KST — 승인한 실험 기준 반영 및 재실행 범위

- **학습 상태.** 17:11 KST의 CP-1 원시 로그는 step 21,051, 171,985,270 targets였다. 실행 명령은 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`, 학습 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`, 로그 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`, 최근 저장 `runs/cp1-language-299ca2b2f83b/cp-1-language-150m.pt`. Vision 본학습 13개·Tokenizer·LM은 기존 이력을 사용한다. 확인 당시 CP-2~5, Teacher 생성 및 최종 Test는 시작 전이었다. 과거 CP-1의 공통 설정 직렬화에는 Vision 기본 epochs 필드가 남아 있으며 실제 학습량은 200M target 기준으로 관리된다.
- **멀티모달 데이터.** `data-cache/multimodal`을 새로 검증한 `/mnt/mini-motif-storage/Mini-Motif-VL/data-cache/multimodal-canonical-v2`에 원자적으로 연결했다. 이전 데이터는 같은 볼륨의 `multimodal`에 보존했다. 동일한 고정 원천·Seed 42에서 Alignment 20K 및 VAL/Test 캡션 각 500건의 내용과 순서가 바이트 단위로 일치한다. 새 Joint·SFT는 각 10K, 각각 625 updates다. 원문 질문·지시문의 관계를 비캡션 27,454건에 기록했다. 실제 6개 목록 및 예비에서 외부 금지 질문 본문 중복 0, Teacher 최초·예비에서 Joint/SFT의 동일 이미지·질문 재사용과 기존 Train에서 보지 않은 이미지 그룹 모두 0이다. [입력 검증](results/multimodal-manifests.json) · [교정 후 감사](results/protocol-inputs-corrected-20261129.json)
- **언어 평가 및 Loss.** `python -m evaluation.check_language_templates`로 고정 문항 6,361개·후보 17,322개를 전수 대조했다. 공식 구분 공백을 보존한 독립 인코딩 후 NFC 문자 손실·문맥 초과 모두 0. `python -m analysis.language_curves --run runs/cp1-language-299ca2b2f83b --output results/language-loss-through-170m --through-validation-targets 170000000 --compact`로 17개 구간을 산출했다. 160–170M 가중평균 Train CE 4.684551, 170M VAL CE 4.727549. 같은 RNG로 실제 CP-0 router 67,584개 가중치를 공식 초기화와 비교한 최대 절대차는 0이었다. [입력 복원](results/language-evaluation-input-audit.json) · [곡선](results/language-loss-through-170m/loss.png) · [초기화 대조](results/router-initialization-parity.json)
- **mHC 보조 분석.** `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 nice -n 12 taskset -c 5,6,7 .venv/bin/python -m analysis.vision_mapping_outliers --representations results/vision-full-20261128/diagnostics/representations --output results/vision-full-20261128/diagnostics/mapping-outliers-cpu --device cpu`. 기존 체크포인트 18개, 고정 VAL 256장으로 CPU BF16에서 1,776행을 측정했다. L8·18,750 step FFN 전후 RMS는 R1 10.26517 → 6.55241, R2 7.78610 → 5.15873. 기존 GPU 측정은 별도 보존. [측정표](results/vision-full-20261128/diagnostics/mapping-outliers-cpu/mapping-outliers.csv) · [그래프](results/vision-full-20261128/diagnostics/mapping-outliers-cpu/mapping-outliers.png). 실행 로그 `runs/vision-mapping-outliers-cpu-20261129.log`.
- **중단·재개 및 최종 평가.** 축소 CPU 학습에서 중간·최종 저장 직후 각각 로그 쓰기를 끊고 재개했다. 연속 학습과 가중치·AdamW·RNG·LR·표본 노출 이력이 일치했다. 축소 CP-5는 추가 SFT 65문항과 KD 44문항으로 각각 유효 target 130개를 달성했다. 손상된 CP-5와 바뀐 CP-4를 거부했다. 최종 평가의 문항·배치 재개, 불완전한 결과 JSON 복구와 분모·해시를 검사했다. Student와 SmolVLM의 전처리·모델·전체 소요시간과 GPU VRAM 측정은 최종 평가 진입점에 연결했다. 실제 VLM 벤치마크 점수·GPU 비용은 해당 체크포인트 평가 시 기록한다.
- **검증 명령과 로그.** `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv-tools/vlm-python/bin/python -m unittest discover -s tests -v`에서 71개 발견, 68개 통과, 3개 skip. 고정 fork의 `TEST_SUPERBPE_FORK=1 .venv-tools/superbpe-python/bin/python -m unittest discover -s tests -p test_superbpe_inheritance.py`까지 합해 고유 테스트 69개 통과. 진행 중인 LM에 GPU를 할당해 CUDA 전용 2개는 이 실행에서 생략했다. 전체 로그 `runs/protocol-corrections-20261129/final-cpu-tests.log`, 재개 시험 `runs/vlm-cpu-interrupted-training-test-20261129.log`. 데이터 구축·예비 생성·독립 재현·검증 로그는 `runs/mm-protocol-audit-20261129/`. 생성 명령은 README의 `data.prepare_multimodal`, `data.teacher_reserve`, `scripts/verify_multimodal_inputs.py --data "$MM" --output "$MM/input-verification.json"`을 따른다.
- 이번 교정의 소스 커밋은 `aafd89669d085b664dc34dbacb24722e2ee4516d`이다.

## 2026-11-29 16:51 KST — 계획·코드·입력 감사와 170M VAL

- [감사 결과](results/protocol-audit-20261129.md)에 실제 질문 중복, CP-5 검수 분류, KoBEST 인코딩과 재개·보고 문제를 기록했다. 16:21 기록의 외부 문항·SFT 질문 배제 검사는 지시문까지 포함한 전체 문자열 기준이었다. 원천 질문 기준 검사의 결과와 차이가 있다. 감사 재현 명령은 `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv-tools/vlm-python/bin/python -m scripts.audit_protocol_inputs`이다. 연구 코드 기준 `490e5cd12f1eeae110171c2b0e68437dc1c2569a`. 기존 manifest와 대기열은 감사 시점 상태를 유지한다.
- CP-1 170M, step 20,808. 고정 500K-target VAL task CE 4.727549, 한국어 4.626129, 영어 4.964193, auxiliary loss 0.00172537. [누적 검증표](results/language-validation-200m.csv)와 Google 연구계획서 §3.6.4 기존 결과 셀에 갱신했다. 다음 정기 VAL은 180M, 다음 체크포인트는 200M이다.
- 학습 명령 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`, 학습 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`. 원시 로그 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`, 최근 저장 `runs/cp1-language-299ca2b2f83b/cp-1-language-150m.pt`.

## 2026-11-29 15:25 KST — Decoder 150M 체크포인트 및 160M까지 정기 검증

- 110M, step 13,464. VAL task CE 4.974636 (한국어 4.879752, 영어 5.196030), auxiliary loss 0.00170317.
- 120M, step 14,688. VAL task CE 4.909022 (한국어 4.811172, 영어 5.137336), auxiliary loss 0.00170826.
- 130M, step 15,912. VAL task CE 4.856160 (한국어 4.757387, 영어 5.086629), auxiliary loss 0.00171133.
- 140M, step 17,136. VAL task CE 4.816884 (한국어 4.715821, 영어 5.052697), auxiliary loss 0.00171940.
- 150M, step 18,360. VAL task CE 4.778097 (한국어 4.677070, 영어 5.013826), auxiliary loss 0.00172123.
- 160M, step 19,584. VAL task CE 4.748747 (한국어 4.646990, 영어 4.986180), auxiliary loss 0.00172244.
- 150M 체크포인트 `runs/cp1-language-299ca2b2f83b/cp-1-language-150m.pt`의 SHA-256 `a32b905e2efed18266cdfa6b01ba1777bdb93b2b2c9c7b6f616fef2efe7ebd1c`이 로그와 일치했다. 다음 정기 검증은 170M, 다음 저장은 최종 200M이다.
- 실행 명령 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`, 학습 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`, 원시 로그 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`, 누적 검증표 `results/language-validation-200m.csv`.

## 2026-11-29 06:15 KST — 실데이터 Alignment·Joint·SFT 목록 준비 및 검증

- `configs/multimodal/caption-prompts.json`에 한국어 “이미지를 설명해 주세요.”와 영어 “Describe the image.”를 고정했다. Google 연구계획서의 Alignment 방법 표에도 반영했다.
- 학습 준비 코드 `ca7d63df8a1819941fe8082b6d251d3af21137d0`, 생성 명령과 원천 인수는 `runs/multimodal-manifests-console-3TqSpwmf/console.log`. 고정 revision의 로컬 캐시로 6개 manifest와 이미지 34,154장을 구축했다. 저장 경로 `/mnt/mini-motif-storage/Mini-Motif-VL/data-cache/multimodal`, 학습 대기열 경로 `data-cache/multimodal`. 데이터셋 SHA-256 `72e72b136ff8e78389f867f65c4a86c1f203d53ef37cd3822b11b6679f53fb3b`.
- Alignment 20,000장(한국어 14,000 + 영어 6,000), VAL caption 500장. 각 후보의 1 epoch 입력에서 253,497개 유효 응답 target, 1,250 step. 동일 데이터 순서 해시 `8a2780acb5ba3269332a3712079607e63ffcfdd0a5a94b1a487bf652ceace08e`. Joint / Instruction SFT도 각 10,000장, 625 step 입력을 검증했다. 이 수치는 준비된 입력 기준이다.
- `.venv-tools/vlm-python/bin/python scripts/verify_multimodal_inputs.py --data data-cache/multimodal --output results/multimodal-manifests.json`. 실제 학습 로더와 응답 마스크·입력 크기, 언어별 수량, 훈련/VAL/Test 이미지 그룹 분리, 외부 벤치마크 이미지·문항 제외 검증 통과. 검증 로그 `runs/multimodal-input-audit-console-7Tw86HOh/console.log`. Teacher 목록은 최초 생성 후보 2,000건이며, CP-5 최종 학습 목록은 Teacher 생성·검수 및 필요시 동일 과제 보충 후 확정한다. 다음 학습은 200M CP-1 완료 후 C4·G*·B0 Alignment다.

## 2026-11-29 06:10 KST — 최종 Vision 연산 시간 측정 연결

- 최종 평가에서 B0와 Alignment VAL로 선정된 후보의 Vision 본학습 체크포인트를 `analysis.kernel_profile`로 측정한다. 기본 출력은 `results/final-evaluation/<variant>-operator-profile.json`이다. B0가 선정되면 한 번만 실행한다.
- 현재 C4·G*·B0 파일을 읽어 SHA-256을 대조하고 호출 대역으로 후보 선택, 중복 방지, 재실행, 다른 체크포인트 결과 거부를 검증했다. 로그 `runs/final-vision-profile-check-console-OvDNJMbN/console.log`. 실제 GPU 시간은 최종 후보 확정 후 기록한다.

## 2026-11-29 05:25 KST — Decoder 100M 정기 검증, 75M·100M 체크포인트 확인

- 80M, step 9,792. VAL task CE 5.267723 (한국어 5.185788, 영어 5.458906), auxiliary loss 0.00167901.
- 90M, step 11,016. VAL task CE 5.157029 (한국어 5.063495, 영어 5.375275), auxiliary loss 0.00168707.
- 100M, step 12,240. VAL task CE 5.057168 (한국어 4.965235, 영어 5.271679), auxiliary loss 0.00169601.
- 75M 체크포인트 `runs/cp1-language-299ca2b2f83b/cp-1-language-75m.pt`, 검증 SHA-256 `767bb46a80c5638e4d6ba1d229f5d3e24226bd7b9f0440fb0d414efe846ecabd`.
- 100M 체크포인트 `runs/cp1-language-299ca2b2f83b/cp-1-language-100m.pt`, 검증 SHA-256 `8624e620ec32df147983e8a1990e4d8441baa87d90f7ed3994f816c2d0b854b3`.
- 실행 명령 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`, 학습 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`, 원시 로그 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`, 누적 검증표 `results/language-validation-200m.csv`. 다음 정기 검증은 110M, 다음 저장은 150M이다.

## 2026-11-29 00:16 KST — Decoder 50M 체크포인트 및 70M까지 정기 검증

- 50M, step 6,120. 고정 0.5M targets에서 VAL task CE 5.661545 (한국어 5.609471, 영어 5.783050), auxiliary loss 0.00164852.
- 60M, step 7,344. 고정 0.5M targets에서 VAL task CE 5.508548 (한국어 5.428923, 영어 5.694339), auxiliary loss 0.00166093.
- 70M, step 8,568. 고정 0.5M targets에서 VAL task CE 5.391206 (한국어 5.312464, 영어 5.574937), auxiliary loss 0.00167196.
- 새 볼륨에 저장된 50M 체크포인트 `runs/cp1-language-299ca2b2f83b/cp-1-language-50m.pt`의 SHA-256 `fc89e890c518e35be9a4e6cba19c5a144fbdc40b498da5c9bd2009d669b0315f`을 학습 로그와 대조했다. 다음 저장은 75M, 다음 정기 VAL은 80M이다.
- 학습 명령 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`, 학습 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`, 원시 로그 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`, 누적 실측표 `results/language-validation-200m.csv`.

## 2026-11-28 18:41 KST — Decoder 30M·40M 정기 검증 완료

- 30M, step 3,672. 고정 0.5M targets에서 VAL task CE 6.096542 (한국어 6.057715, 영어 6.187139), auxiliary loss 0.00162395.
- 40M, step 4,896. 고정 0.5M targets에서 VAL task CE 5.824888 (한국어 5.767638, 영어 5.958470), auxiliary loss 0.00163934.
- 명령 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`, 학습 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`, 원시 로그 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`, 누적 정기 검증표 `results/language-validation-200m.csv`. 최근 체크포인트 `runs/cp1-language-299ca2b2f83b/cp-1-language-20m.pt`, 다음 저장은 50M.

## 2026-11-28 15:39 KST — Decoder 체크포인트 저장소 전환

- 사용자 승인 후 ext4 볼륨을 읽기 전용으로 확인하고 `/mnt/mini-motif-storage/Mini-Motif-VL`에 전용 폴더를 만들었다. 복사 이후 가용 공간은 236 GiB. Decoder 0/10M/20M 체크포인트를 복사하여 학습 로그에 기록한 SHA-256과 모두 대조했다.
- 학습 경로 `runs/cp1-language-299ca2b2f83b`는 새 볼륨의 `Mini-Motif-VL/runs/cp1-language-299ca2b2f83b`로 연결했다. 기존 체크포인트와 연속된 원본 `metrics.jsonl`은 `runs/storage-setup/original-cp1-language-299ca2b2f83b/`에 보존했다. Trainer가 참조하는 디렉터리에서 임시 파일 쓰기와 rename을 검증했다.
- 같은 프로세스(PID 190005)에서 경로 전환 직전 2,947 step / 24,076,827 targets와 직후 2,948 step / 24,084,994 targets를 확인했다. 명령 `bash scripts/run_logged.sh cp1-storage-cutover python3 runs/storage-setup/relocate-current-decoder.py`, 로그 `runs/cp1-storage-cutover-console-bjopJQEJ/console.log`, 실행 중인 학습 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`. 다음 지정 체크포인트는 50M이다.
- 이후 CP-2~5의 작업 경로 `runs/vlm-series-20261128`도 새 볼륨의 동명 디렉터리에 연결했다.

## 2026-11-28 15:31 KST — Vision 비교 및 본학습 진단 완료, Decoder 20M 체크포인트 확인

- 내부 Vision 12종과 DeiT-S/16 각 10 epoch 완료. Alignment 대상 C4(최종 VAL CE 2.507414, Top-1 38.10%), G*(2.569622, 37.50%) 및 B0(2.763667, 33.14%). 선택 근거와 해시는 `results/vision-full-20261128/selection-finalists.json`.
- 본학습 고정 VAL256 표현 분석 5종 × 6시점과 동일 16장 loss landscape 3종 × 6시점이 완료됐다. 그림·측정 CSV는 `results/vision-full-20261128/diagnostics/`, 측정 실행 로그는 `runs/vision-full-diagnostics-latest.log`. 13개 모델의 Train/VAL 곡선·요약은 `results/vision-full-20261128/curves/all-ce.png` 및 `all-summary.csv`, 실행 명령·개별 경로는 `runs/vision-all-full-curves-console-aD1cNb6x/console.log`.
- Decoder 사전학습은 11:30 KST에 시작했다. 승인된 200M target(140M KO/60M EN) 스케줄. 명령 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`, 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`, 콘솔 `runs/cp1-console-DKzajbLI/console.log`, 누적 토큰·Task CE·aux 및 층별 라우팅 지표 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`.
- 10M, step 1,224: 고정 0.5M VAL task CE 7.342203 (KO 7.333124, EN 7.363387), aux 0.00158014. 체크포인트 `runs/cp1-language-299ca2b2f83b/cp-1-language-10m.pt`, 검증 SHA-256 `86cf0bd3660b5f05ce90933c0d7882b3afef8d8b4048e7560b5b93e8fd3a3ff7`.
- 20M, step 2,448: 고정 0.5M VAL task CE 6.495304 (KO 6.470767, EN 6.552555), aux 0.00160169. 체크포인트 `runs/cp1-language-299ca2b2f83b/cp-1-language-20m.pt`, 검증 SHA-256 `0d5b643a37a1077e8a27e8c95bde4857104f162a863207f9c142f4cdda6510c0`.
- 중간 체크포인트 파일 해시가 기록과 일치했다. 검증 로그 `runs/cp1-20m-verify-console-rttKDIAZ/console.log`, 층별 검증 측정은 `results/language-20m-validation.json`. 10M→20M VAL 완료 시각 간격은 약 1시간 43분. 이 속도가 유지되면 200M 도달 예상은 11월 29일 22시 전후 KST. 15:29 KST 디스크 여유 5.3 GiB, 이후 5개 체크포인트는 현재 크기 기준 합계 약 9.0 GiB. 추가 저장 경로 확인 필요.

## 2026-11-28 11:23 KST — GSTAR 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.569622, Top-1 37.50%, 최저 정기 VAL CE 2.569622. Tokens@Loss(4.50, 4.00) 2,941,568, 5,880,000.
- 전체 wall 0.9468시간, peak allocated 0.693 GiB. 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`. `bash scripts/run_logged.sh gstar-full .venv/bin/python -m training.vision --variant gstar --full --selection results/vision-full-20261128/selection-hybrid.json`. 로그 `runs/gstar-full-20261128T012659Z-eaad590a/metrics.jsonl`, 체크포인트 `runs/gstar-full-20261128T012659Z-eaad590a/cp-1-vision-gstar.pt`, SHA-256 `993b021f93ed91346aef58080593316057223dd3f4d4989df3911f0dd379c195`. 최종 성능과 GPU 측정 `results/vision-full-20261128/gstar.json`.

## 2026-11-28 10:26 KST — G0 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.738241, Top-1 33.44%, 최저 정기 VAL CE 2.738241. Tokens@Loss(4.50, 4.00) 2,941,568, 5,880,000.
- 전체 wall 0.2303시간, peak allocated 0.353 GiB. 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`. `bash scripts/run_logged.sh g0-full .venv/bin/python -m training.vision --variant g0 --full`. 로그 `runs/g0-full-20261128T011305Z-b59a2ef7/metrics.jsonl`, 체크포인트 `runs/g0-full-20261128T011305Z-b59a2ef7/cp-1-vision-g0.pt`, SHA-256 `a234013d739c2507731b5f646d98f0287ef88bcfe1affb4536de708846341e8d`. 최종 성능과 GPU 측정 `results/vision-full-20261128/g0.json`.

## 2026-11-28 10:12 KST — C4 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.507414, Top-1 38.10%, 최저 정기 VAL CE 2.507414. Tokens@Loss(4.50, 4.00) 2,941,568, 5,880,000.
- 전체 wall 0.9520시간, peak allocated 0.694 GiB. 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`. `bash scripts/run_logged.sh c4-full .venv/bin/python -m training.vision --variant c4 --full --selection results/vision-full-20261128/selection-axes.json`. 로그 `runs/c4-full-20261128T001549Z-45f517c8/metrics.jsonl`, 체크포인트 `runs/c4-full-20261128T001549Z-45f517c8/cp-1-vision-c4.pt`, SHA-256 `39120a5fd3ca4697bab64aada9997ca0a22a17de9cee50f0013d570efaf793d3`. 최종 성능과 GPU 측정 `results/vision-full-20261128/c4.json`.

## 2026-11-28 09:15 KST — C3 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.652764, Top-1 35.36%, 최저 정기 VAL CE 2.652764. Tokens@Loss(4.50, 4.00) 2,941,568, 5,880,000.
- 전체 wall 0.8896시간, peak allocated 0.657 GiB. 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`. `bash scripts/run_logged.sh c3-full .venv/bin/python -m training.vision --variant c3 --full --selection results/vision-full-20261128/selection-axes.json`. 로그 `runs/c3-full-20261127T232218Z-7e18d683/metrics.jsonl`, 체크포인트 `runs/c3-full-20261127T232218Z-7e18d683/cp-1-vision-c3.pt`, SHA-256 `f177d4017c753e93721782559943c7509f81f63d4d4fd934410c5be23ea3c903`. 최종 성능과 GPU 측정 `results/vision-full-20261128/c3.json`.

## 2026-11-28 08:22 KST — C2 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.607960, Top-1 35.88%, 최저 정기 VAL CE 2.607960. Tokens@Loss(4.50, 4.00) 2,941,568, 5,880,000.
- 전체 wall 0.7866시간, peak allocated 0.621 GiB. 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`. `bash scripts/run_logged.sh c2-full .venv/bin/python -m training.vision --variant c2 --full --selection results/vision-full-20261128/selection-axes.json`. 로그 `runs/c2-full-20261127T223459Z-5f51c377/metrics.jsonl`, 체크포인트 `runs/c2-full-20261127T223459Z-5f51c377/cp-1-vision-c2.pt`, SHA-256 `7811db77330683ff2451718243475549b75e652d939878ac1b0eaaea61764384`. 최종 성능과 GPU 측정 `results/vision-full-20261128/c2.json`.

## 2026-11-28 07:34 KST — C1 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.556571, Top-1 37.14%, 최저 정기 VAL CE 2.556571. Tokens@Loss(4.50, 4.00) 2,941,568, 5,880,000.
- 전체 wall 0.4579시간, peak allocated 0.495 GiB. 코드 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`. `bash scripts/run_logged.sh c1-full .venv/bin/python -m training.vision --variant c1 --full --selection results/vision-full-20261128/selection-axes.json`. 로그 `runs/c1-full-20261127T220724Z-3f25016a/metrics.jsonl`, 체크포인트 `runs/c1-full-20261127T220724Z-3f25016a/cp-1-vision-c1.pt`, SHA-256 `e1d1d289eb08eb1b0b36da39537904143bd6d9b811de1f33fe45a00066a4e759`. 최종 성능과 GPU 측정 `results/vision-full-20261128/c1.json`.

## 2026-11-28 07:07 KST — DEIT-S16 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.921369, Top-1 30.20%, 최저 정기 VAL CE 2.921369. Tokens@Loss(4.50, 4.00) 2,941,568, 8,821,568.
- 전체 wall 0.2168시간, peak allocated 0.446 GiB. 코드 `59ddc2857bd55166a814b5da0e1a65a901850897`. `bash scripts/run_logged.sh deit-s16-full .venv/bin/python -m training.vision --variant deit-s16 --full`. 로그 `runs/deit-s16-full-20261127T215409Z-31c9da52/metrics.jsonl`, 체크포인트 `runs/deit-s16-full-20261127T215409Z-31c9da52/cp-1-vision-deit-s16.pt`, SHA-256 `f3859e8117e29f696e912c1b848b4d86215d180cc584f0e76cf89d98cfa39964`. 최종 성능과 GPU 측정 `results/vision-full-20261128/deit-s16.json`.

## 2026-11-28 06:58 KST — 본학습 진단 입력 검증

- B0·A1·F2·R1·R2에서 0/10/25/50/75/100%에 해당하는 30개 실제 체크포인트를 CPU mmap으로 열어 step과 설정 해시를 대조했다. 진행률별 step은 0, 1,875, 4,688, 9,375, 14,063, 18,750이다. `.venv/bin/python scripts/run_vision_diagnostics.py --list-checkpoints`로 경로를 확인한다.
- 기존 Pilot surface를 재사용해 세 모델의 각 441점, 체크섬, 중앙 CE, 공통 VAL ID를 확인하고 그림을 렌더링했다. 서로 다른 step의 조합이 거부됨을 검증했다. 검증 로그 `runs/vision-full-diagnostics-preflight-console-EH4aaLyI/console.log`.
- 본학습 진단은 Vision 조합 선정 직후 GPU 대기열에서 실행한다. 계획된 그림·CSV 경로는 `results/vision-full-20261128/diagnostics/`이다. 현재 실측 결과표에는 완료된 실험만 반영했다.

## 2026-11-28 06:54 KST — R2 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.827024, Top-1 32.02%, 최저 정기 VAL CE 2.811118. Tokens@Loss(4.50, 4.00) 2,941,568, 8,821,568.
- 전체 wall 0.7228시간, peak allocated 0.584 GiB. 코드 `f739ec1c2c14d93c7dd8a5ead858675052f8b3d3`. `bash scripts/run_logged.sh r2-full .venv/bin/python -m training.vision --variant r2 --full`. 로그 `runs/r2-full-20261127T211040Z-369570d0/metrics.jsonl`, 체크포인트 `runs/r2-full-20261127T211040Z-369570d0/cp-1-vision-r2.pt`, SHA-256 `6900731134029a0d9d7e3de968fa8f71f266a5dbb3d0819d8e99a80f4b56ea7e`. 최종 성능과 GPU 측정 `results/vision-full-20261128/r2.json`.
- 여섯 개별 후보의 VAL은 각 20회, Train CE는 각 18,750 step을 검증했다. 여섯 후보 중 A1이 가장 낮은 최종 VAL CE(2.648012)와 가장 높은 Top-1(35.60%)을 기록했다. B0 대비 A1과 F2의 두 번째 목표(CE 4.00) 도달 토큰은 8,821,568에서 5,880,000으로 33.35% 줄었다.
- 그래프는 Train CE의 겹치지 않는 100-step 구간 평균과 정기 VAL 원시값을 표시한다. `results/vision-full-20261128/curves/individual-ce.png`와 `individual-summary.csv`, 원시값 112,620행은 `runs/vision-six-mean-curves-20261128/ce-by-step.csv`. 재현 명령 `.venv/bin/python -m analysis.vision_curves --runs runs/{b0,a1,f1,f2,r1,r2}-full-2* --thresholds 4.50 4.00 --output runs/vision-six-mean-curves-20261128`, 로그 `runs/vision-six-mean-curves-console-mtk75xj7/console.log`.

## 2026-11-28 06:10 KST — R1 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.738755, Top-1 33.74%, 최저 정기 VAL CE 2.738755. Tokens@Loss(4.50, 4.00) 2,941,568, 8,821,568.
- 전체 wall 0.7253시간, peak allocated 0.584 GiB. 코드 `f739ec1c2c14d93c7dd8a5ead858675052f8b3d3`. `bash scripts/run_logged.sh r1-full .venv/bin/python -m training.vision --variant r1 --full`. 로그 `runs/r1-full-20261127T202701Z-0dd22ac0/metrics.jsonl`, 체크포인트 `runs/r1-full-20261127T202701Z-0dd22ac0/cp-1-vision-r1.pt`, SHA-256 `e6309ec8374c25f68edecf744a86517a7a2b61532adeea828f60fb74309cb398`. 최종 성능과 GPU 측정 `results/vision-full-20261128/r1.json`.

## 2026-11-28 05:27 KST — 토크나이저 4종 비교 완료

- 고정된 한국어·영어 각 1,000문서를 평가했다. BPE32K 대비 SuperBPE32K 토큰 절감률은 한국어 5.14%, 영어 13.21%, SuperBPE64K는 15.17%, 23.14%였다. 세 토크나이저 모두 두 언어에서 1,000/1,000건을 정확히 복원했다. Motif-3 원본의 절감률은 8.59%, 28.73%, 정확 복원은 각각 999건, 994건이었다.
- 학습·평가 코드에 PR #28의 상속 수정이 포함됐다. 본학습용 토크나이저는 승인된 SuperBPE32K다. 64K 모델은 `data-cache/tokenizers-200m/super64/tokenizer.json`, 원시 지표와 그래프는 `results/tokenizer-comparison-200m.json`, `results/tokenizer-comparison-200m.png`에 있다.
- `.venv-tools/superbpe-python/bin/python -m tokenizer.train --documents data-cache/language-documents-200m --output data-cache/tokenizers-200m/super64 --recipe super64` · 로그 `runs/tokenizer-super64-console-n9f1txMP/console.log`.
- `.venv-tools/vlm-python/bin/python -m tokenizer.compare --documents data-cache/language-documents-200m --bpe32 data-cache/tokenizers-200m/bpe32/tokenizer.json --super32 data-cache/tokenizers-200m/super32/tokenizer.json --super64 data-cache/tokenizers-200m/super64/tokenizer.json --motif /home/wang/.cache/huggingface/hub/models--Motif-Technologies--Motif-3/snapshots/2ed2ed5cfabffa10fdabb2fc0d0288f8e6de893a/tokenizer.json --output results/tokenizer-comparison-200m.json` · 로그 `runs/tokenizer-comparison-console-lQvzruuT/console.log`.
- `.venv/bin/python -m analysis.tokenizer_figure --metrics results/tokenizer-comparison-200m.json --output results/tokenizer-comparison-200m.png` · 로그 `runs/tokenizer-comparison-figure-console-XUQGOSYU/console.log`.

## 2026-11-28 05:26 KST — F2 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.665964, Top-1 34.72%, 최저 정기 VAL CE 2.665964. Tokens@Loss(4.50, 4.00) 2,941,568, 5,880,000.
- 전체 wall 0.4045시간, peak allocated 0.452 GiB. 코드 `94c9255371b783ed1960238f91f0eafe041654f0`. `bash scripts/run_logged.sh f2-full .venv/bin/python -m training.vision --variant f2 --full`. 로그 `runs/f2-full-20261127T200237Z-b2d5edfe/metrics.jsonl`, 체크포인트 `runs/f2-full-20261127T200237Z-b2d5edfe/cp-1-vision-f2.pt`, SHA-256 `6aac4e75437ce7f9cb7f3e8bf2e2bbb7c8ba3364dcdd4636f2643f74da351c11`. 최종 성능과 GPU 측정 `results/vision-full-20261128/f2.json`.

## 2026-11-28 05:15 KST — SuperBPE64K 상속 오류 복구

- 이전 시도는 `runs/tokenizer-super64-console-3Jg7ckyk/console.log`에서 04:43:40 KST 종료 코드 1. 49,152개 전환 어휘의 48,888개 merge 중 두 번째 pre-tokenizer에서 공백+줄바꿈(`Ġ`+`Ċ`) 쌍이 관측되지 않아 고정 fork가 해당 규칙을 건너뛰고 48,887개만 상속했다. 최종 prefix 검사에서 이를 검출했다.
- `tokenizer/preserve-inherited-merges.patch`는 빈도가 0인 기존 쌍에 빈 위치 집합을 사용해 어휘 ID와 merge 순위를 유지한다. 원천 commit `757f2a55c0820ed47064e1fe473deea39b7b611b`. 빌드 로그 `runs/superbpe-inheritance-build-console-TZrF1dPJ/console.log`. `TEST_SUPERBPE_FORK=1 PYTHONPATH=tests .venv-tools/superbpe-python/bin/python -m unittest -v test_superbpe_inheritance`에서 관측되지 않는 기존 쌍과 새 쌍의 순위·ID·어휘 크기 검증 통과. 로그 `runs/superbpe-inheritance-test-console-RTjDQtKo/console.log`.
- 05:15:44 KST 같은 corpus·전환점·최종 어휘로 실패한 64K 비교군을 재시작했다. 재시도 콘솔 `runs/tokenizer-super64-console-n9f1txMP/console.log`. 본학습용 SuperBPE32K·200M packing·BPE32K의 기존 완료 자료를 재사용했다. A1 및 F1 최종 검증은 연구계획서 결과표와 GitHub PR #26·#27에 반영했다.

## 2026-11-28 05:02 KST — F1 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.926014, Top-1 29.66%, 최저 정기 VAL CE 2.926014. Tokens@Loss(4.50, 4.00) 2,941,568, 8,821,568.
- 전체 wall 0.2280시간, peak allocated 0.336 GiB. 코드 `94c9255371b783ed1960238f91f0eafe041654f0`. `bash scripts/run_logged.sh f1-full .venv/bin/python -m training.vision --variant f1 --full`. 로그 `runs/f1-full-20261127T194852Z-862a9112/metrics.jsonl`, 체크포인트 `runs/f1-full-20261127T194852Z-862a9112/cp-1-vision-f1.pt`, SHA-256 `f6d2238ef5fa650468afbb4661a339364e546500d826ce3d6ea9707589988a74`. 최종 성능과 GPU 측정 `results/vision-full-20261128/f1.json`.

## 2026-11-28 04:48 KST — A1 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.648012, Top-1 35.60%, 최저 정기 VAL CE 2.648012. Tokens@Loss(4.50, 4.00) 2,941,568, 5,880,000.
- 전체 wall 0.3292시간, peak allocated 0.396 GiB. 코드 `90b1f11ef5af0eab527dfa4155ab2590fd21293b`. `bash scripts/run_logged.sh a1-full .venv/bin/python -m training.vision --variant a1 --full`. 로그 `runs/a1-full-20261127T192901Z-6d5a5c22/metrics.jsonl`, 체크포인트 `runs/a1-full-20261127T192901Z-6d5a5c22/cp-1-vision-a1.pt`, SHA-256 `6e736162dae336acc1a4c3f99e3cc77d6d4cb6a2c657ef4bcc20894106a3cf53`. 최종 성능과 GPU 측정 `results/vision-full-20261128/a1.json`.

## 2026-11-28 04:35 KST — B0 전체 곡선과 후속 평가 진입점

- `python -m analysis.vision_curves --runs runs/b0-full-20261127T191253Z-cbf37dd3 --output runs/b0-full-curve-20261128 --thresholds 4.50 4.00`. 18,750 train step 및 20개 정기 VAL을 확인하고 실측 곡선과 요약 CSV를 생성했다. 결과 `results/vision-full-20261128/curves/b0-ce.png`, `b0-summary.csv`, 전체 step별 값 `runs/b0-full-curve-20261128/ce-by-step.csv`. 로그 `runs/b0-full-curve-console-oXl1ARLr/console.log`.
- B0 CP-1의 코드·측정값은 PR #22, 200M packing 및 CP-2~5 연속 실행 코드는 PR #23에 기록했다. 승인된 MoE 계수 배열이 한 층씩 밀린 파일을 거부하는 테스트 통과. `runs/routing-config-guard-console-hHc9kMR8/console.log`.

## 2026-11-28 04:33 KST — LM 실제 학습 입력 완성

- 04:27:06 SuperBPE 32K 학습 정상 종료. Train 한국어 146,800,640 bytes, 영어 62,914,560 bytes, 8 special tokens, 24,576에서 전환, 최종 vocab 32,768. 학습 명령과 로그 `runs/tokenizer-super32-console-8SAza5Dh/console.log`, 실제 tokenizer `data-cache/tokenizers-200m/super32/tokenizer.json`. SHA-256 및 train manifest는 `results/superbpe32-200m.json`. 04:32:23 BPE32K 비교군 학습도 정상 종료. SuperBPE64K 및 동일 held-out 4종 비교 진행.
- 04:30:39 `.venv-tools/vlm-python/bin/python -m data.language --documents data-cache/language-documents-200m --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --output data-cache/language-packed-200m` 정상 종료. 6개 실제 파일 길이와 SHA-256을 다시 확인했다. 한국어/영어 Train 140,000,000/60,000,000, VAL 및 Test 각각 350,000/150,000 유효 targets. 로그 `runs/language-packing-console-EWacG5Zi/console.log`, 데이터 해시 `results/language-packed-200m.json`. 연구계획서 Tokenizer 및 학습 단계 표에 반영했다.
- MoE·단계 예산 코드 `dbac633ee241ffaf18ce5fc0fd2aafb4a27e03f7`는 PR #21로, 완료 B0 실측은 PR #22로 병합했다. `mini-motif-decoder-200m-20261128`은 Vision 선정 완료 후 공통 LM을 시작하고, `mini-motif-vlm-20261128`은 공통 LM 및 멀티모달 manifest 완료 후 정렬 후보 학습을 시작한다. 합성 재진입 테스트에서 완료된 Alignment의 원본 CP-1과 tokenizer 검증, 다른 parent 거부를 확인했다. `runs/vlm-series-tests-latest.log`.

## 2026-11-28 04:28 KST — B0 10-epoch 본학습 완료

- Train 300,000장 노출, 58,800,000 patch tokens, 18,750 step. 최종 VAL 5,000장 CE 2.763667, Top-1 33.14%, 최저 정기 VAL CE 2.763602. Tokens@Loss(4.50, 4.00) 2,941,568, 8,821,568.
- 전체 wall 0.2666시간, peak allocated 0.354 GiB. 코드 `471bd8f98a215f364a3660fff8bcd82fd8a4aed2`. `bash scripts/run_logged.sh b0-full .venv/bin/python -m training.vision --variant b0 --full`. 로그 `runs/b0-full-20261127T191253Z-cbf37dd3/metrics.jsonl`, 체크포인트 `runs/b0-full-20261127T191253Z-cbf37dd3/cp-1-vision-b0.pt`, SHA-256 `970dcb6b41b8886713e81e257e26af39cf06fb74fafc7315906b533714707e4f`. 최종 성능과 GPU 측정 `results/vision-full-20261128/b0.json`.

## 2026-11-28 04:26 KST — MoE reduction 검증과 CP-2~5 예산 확정

- 사용자 지정 Student 층 번호(1부터)로 Dense 1층 제외, 2층 2.4e-4, 3–5층 2e-4, 6–12층 1e-4를 적용한다. Bias는 expert별 `1e-3 × sign(mean_count − expert_count)`를 더한다. 원본 Motif는 0부터 센 layer_id를 사용한다. Student 매핑과 reduction 근거를 구분해 기록한다. 설정은 `configs/language/motif-routing.json`, 단계 예산은 `configs/multimodal/stages.json`.
- 원본 `f2cad4115bde073bc61dead4dce8db9711db0ab6`의 C4 from-scratch recipe, MoE Triton 커널, 모델의 층 합산, train.py의 CE/aux backward와 optimizer.py의 bias 갱신을 Git blob과 대조했다. 기존 구현은 microbatch의 유효 target 수에 비례해 aux를 가중하고 bias delta의 평균을 제거했다. LM 본학습 전에 이를 원본의 microbatch 평균 및 중심화 없는 sign update로 수정했다. CE 분모는 전체 유효 target 합계, sequence-wise aux는 11층 가중합 후 실제 microbatch 수로 나눈다. Alignment는 Decoder·bias 동결, 목적함수는 caption CE, aux는 관측치다.
- `CUDA_VISIBLE_DEVICES="" TRITON_INTERPRET=1 OMP_NUM_THREADS=1 .venv/bin/python -m analysis.routing_parity --kernel runs/motif-reference-f2cad411/llm_training/layers/moe/kernels/aux_loss.py --output results/motif-routing-parity.json`. 고정 원본 Triton 커널을 CPU 인터프리터에서 직접 실행했다. 합성 3개 microbatch, 시퀀스 길이 5/13/9, 유효 target 3/19/7. 원본·Student 목적함수 0.6447366476, 절대 차이 0, router score gradient 최대 절대차 9.10e-13 이하. 실제 학습 CE는 각 run의 metrics.jsonl에 기록한다. 로그 `runs/motif-routing-parity-console-s8M9elCi/console.log`.
- Task CE·aux 분리, 층별 8개 expert 할당 수·비율, gate/할당 entropy, max/mean·CV 로그 추가. CPU 층별 매핑·정규화·bias·동결·epoch·CP-5 동일 예산 관련 9개 검증 통과. `runs/routing-stage-tests-console-rIvwz1sY/console.log`. CP-2 후보 모두 같은 Seed·표본 순서·Connector init·1,250-step LR 스케줄. CP-3/4 각 625 step. CP-5 유효 토큰 매칭 유지. 추가 epoch는 VAL 확인 후 별도 제안한다.
- 04:21 ETRI의 검증된 COCO 이미지 10,700개를 `data-cache/mm-source-pool/examples.sqlite`에 인덱싱했다. 로그 `runs/mm-pool-etri-console-YgOj3Tsx/console.log`. Vision 구조 비교 및 실제 200M packing 완료 후 `mini-motif-decoder-200m-20261128`이 공통 Decoder를 처음부터 시작한다.

## 2026-11-28 04:13 KST — 계획서 §4.2 Vision 본학습과 LM 원문 준비 시작

- 04:12:52 KST, 본학습 첫 업데이트 전 L₁*=4.50, L₂*=4.00을 `runs/vision-series-20261128/protocol.json`에 기록했다. 같은 값은 `configs/vision/comparison_protocol.json`과 계획서 §3.2에 있다. Seed 42, 30,000장 × 10 epochs, 유효 batch 16, 18,750 step, 후보당 58.8M patch tokens. 두 번 연속 도달한 정기 VAL의 첫 지점으로 Tokens@Loss를 집계한다.
- 학습 커밋 `471bd8f98a215f364a3660fff8bcd82fd8a4aed2`. `bash scripts/run_logged.sh b0-full .venv/bin/python -m training.vision --variant b0 --full`. 실행 `runs/b0-full-20261127T191253Z-cbf37dd3`, 콘솔 `runs/b0-full-latest.log`. 첫 938 step에서 VAL 5,000장 CE 4.283786, Top-1 5.60%, 누적 15,008장, 2,941,568 patch tokens. `step-000938.pt` 저장. 최종 성능은 18,750 step에서 기록한다.
- 지속 실행 단위 `mini-motif-vision-20261128`는 B0, A1, F1, F2, R1, R2, DeiT-S/16 순으로 각각 10 epochs를 학습한다. 매번 마지막 VAL과 CP-1을 `analysis.vision_metrics`로 확인하고 `results/vision-full-20261128/<variant>.json`에 기록한 뒤 다음 후보를 시작한다. 재현 명령 `bash scripts/run_vision_series.sh`, 전체 순차 로그 `runs/vision-series-20261128/queue.log`.
- CPU 단위 `mini-motif-language-data-20261128`에서 고정 FineWeb revision과 기존 문서 분할 코드를 사용한다. 문서 ID, NFC 본문, URL을 기준으로 중복을 제외하고 외부 벤치마크 문항을 필터링한다. 재현 명령 `bash scripts/run_language_data.sh`, 단계 로그 `runs/language-documents-latest.log`, 전체 `runs/vision-series-20261128/language-data.log`. SuperBPE 32K(동일 Train 원문 200 MiB), 200M packing, BPE32K·SuperBPE64K 및 고정 Motif 비교로 이어진다.

- 04:15:11 KST 원문 분할 검증 완료. 한국어 Train 313,572, VAL 730, Test 774문서. 영어 Train 105,225, VAL 269, Test 251문서. Tokenizer 비교용 held-out은 언어마다 1,000문서다. 분할별 원문 SHA-256과 제외 집계는 `results/language-documents-200m.json`. 같은 시각 SuperBPE32K 실제 학습을 시작했다. 로그 `runs/tokenizer-super32-console-8SAza5Dh/console.log`.

## 2026-11-28 03:49 KST — 한국어 QA용 COCO 이미지 캐시 완료

- 03:41:08 KST 정상 종료. `.venv-tools/vlm-python/bin/python -m data.etri_images --output data-cache/coco2017 --count 10700`. 로그 `runs/etri-coco-images-console-3oWs0mfN/console.log`. 다운로드 코드와 원천 revision은 각각 `data/etri_images.py`와 ETRI `4c0bdb2f3172a7fe4b458510ffd91accb2ed779b`에 고정되어 있다. 검증 시점 main `0b8e46bcb9cd812a35795d2d28792a058cab98c4`.
- `data-cache/coco2017/images.sqlite`의 10,700행 전부를 `train2017/`의 JPEG 크기·SHA-256과 대조했다. 총 1,747,953,440 bytes, 고유 RGB 해시 10,700개. 이름순으로 각 행의 name, sha256, rgb_sha256, bytes를 탭 구분하고 LF를 붙인 목록의 SHA-256은 `ede47b9b84ea864140b1996071a94196e2c67869cf4c428335e647bca621da0f`. 이 수량은 학습 단계별 분할 전 원본 이미지 수다. 연구계획서 한국어 QA 원천 표에 반영했다.

## 2026-11-28 03:18 KST — Vision Pilot Loss Landscape

- FineWeb 원문 검증 및 200M 문서 준비 경로는 [PR #16](https://github.com/DoMaBaem/Mini-Motif-VL/pull/16)에서 병합했다. 코드 `6fedabdbc448f6d331fedf148af0e3ca492ca817`. 연구계획서의 Language 데이터 행에 필터 전 원문 행 수와 해시 검증을 기록했다.
- 기존 B0/R1/R2의 step 100 가중치를 읽어 연구계획 §3.4의 21×21 격자(±0.1)를 측정했다. 고정 VAL 목록의 같은 첫 16장, 총 1,323개 CE. 확률적 방향은 Seed 42와 모듈 이름·축으로 고정했다. Conv2d/Linear 출력 filter별로 원래 norm에 맞추고 bias·norm·기타 제어 파라미터는 고정했다. 원점과 원본 checkpoint의 CE가 각 모델에서 일치했다. 중심 CE는 B0 4.585392, R1 4.585602, R2 4.585776. 이 수치는 16장 진단이며, Pilot의 5,000장 VAL CE는 별도다.
- `.venv/bin/python -m analysis.vision_landscape --checkpoint <pilot-run>/step-000100.pt --data data-cache/imagenet100 --sample-manifest results/representation-pilot-20261128/val-ids.txt --output results/landscape-pilot-20261128/<variant>`. 원본 checkpoint 경로·SHA, 16개 ID, 격자 CSV 해시는 변형별 `summary.json`. 전 지점 실측은 `surface.csv`. 단계별 로그 `runs/{b0,r1,r2}-pilot-landscape-latest.log`.
- `python -m analysis.landscape_figure --root results/landscape-pilot-20261128`. 중심 대비 CE 차이를 공통 색 범위로 시각화한 `landscape.png`, 로그 `runs/landscape-pilot-figure-console-FJxpYh9y/console.log`. 연구계획 §3.4의 기존 표 세 행에 Pilot 근거와 그림 경로를 반영했다.

## 2026-11-28 03:16 KST — FineWeb 원문 준비

- 200M 변경 코드 `7f77b41fce34bb18577bc3b7024bd05ca78b8523`, [PR #15](https://github.com/DoMaBaem/Mini-Motif-VL/pull/15) 병합 `2594cb0613b0fff9bfbf3c27fea1732d005c4eac`.
- `.venv-tools/vlm-python/bin/python -m data.fineweb_source --language <ko|en> --output results/fineweb-<ko|en>-source.json`. 고정 revision 첫 원문 shard의 크기·SHA-256을 Hugging Face LFS 원본과 대조하고 Parquet의 id/url/text 스키마를 확인했다. 로그 `runs/fineweb-ko-source-console-WUr8hCYt/console.log`, `runs/fineweb-en-source-console-J16pN1WE/console.log`.
- ko 원문 파일 4,843,447,983 bytes, 2,772,000행. 파일명·revision·해시는 `results/fineweb-ko-source.json`.
- en 원문 파일 2,298,386,349 bytes, 818,958행. 파일명·revision·해시는 `results/fineweb-en-source.json`.
- 문서 분할 후보 생성기는 고정 토큰 예산에서 VAL/Test 비율을 산출한다. 제외 인덱스 SHA-256 및 문항 문자열 52,233개 확인. 관련 합성 테스트 2개 통과, `runs/fineweb-pool-tests-console-PYSmfyD6/console.log`. 원문 행 수는 필터·분할 전 집계다. 실제 tokenizer·packing은 확정한 중복 처리 기준으로 분할한 뒤 진행한다.

## 2026-11-28 03:13 KST — 공통 Decoder 200M 전환

- 03:05 KST 기존 프로세스와 `runs/`를 확인했다. FineWeb 한국어 원문 캐시 작업 진행 중. LM 본학습 프로세스, CP-0/CP-1 Language 및 해당 optimizer 상태가 없어 처음부터 200M 스케줄을 사용할 수 있다. 이전 100M 처리시간 추정과 Pilot 기록은 아래에 보존한다.
- 기준 소스 `f25b6ffa7d725ec31251190e96f716028bf82fd8`. 한국어 140M, 영어 60M의 실제 next-token 위치를 열거해 391,680개 시퀀스와 24,480개 optimizer 업데이트를 확인했다. 최초 1,224 step에서 LR이 1e-4까지 선형 증가하고 24,480 step에서 1e-6까지 cosine decay한다. SuperBPE 원문 200 MiB, vocabulary 32K, VAL/Test 각각 350K KO + 150K EN. Seed 42.
- 10/20/50/75/100/150/200M은 각각 step 1,224 / 2,448 / 6,120 / 9,180 / 12,240 / 18,360 / 24,480. VAL은 10M마다 총 20회이며 75M에서는 체크포인트만 저장한다. 예정 파일은 `runs/cp1-language-<id>/cp-1-language-{10,20,50,75,100,150,200}m.pt`. 후속 단계는 200M만 사용한다. 각 파일에는 AdamW, scheduler를 결정하는 step·전체 설정, 언어별 cursor, 누적 CE 합계, RNG를 저장한다. step별 CE·누적 CE·target tokens·LR과 체크포인트 SHA-256은 같은 폴더의 `metrics.jsonl`에 기록한다.
- `bash scripts/run_logged.sh language-200m-audit .venv/bin/python -m analysis.language_budget --timing results/decoder-runtime-20261128.json --output results/language-budget-200m.json`. 로그 `runs/language-200m-audit-console-cb9yQBvO/console.log`. 이전 합성 입력 RTX 5070 진단의 1,586.57 train targets/s를 적용해 35.02시간, VAL 0.21시간, 합계 35.23시간으로 환산했다. 체크포인트 I/O 등은 별도이며 Decoder 예산은 40시간이다.
- `OMP_NUM_THREADS=2 PYTHONPATH=tests bash scripts/run_logged.sh language-200m-tests .venv/bin/python -m unittest -v test_language_budget test_language_resume test_internal_evaluation`. 관련 테스트 6개 통과. 로그 `runs/language-200m-tests-console-BgQoYSru/console.log`. 축소 CUDA 모델로 7개 파일을 저장하고 75M 상당 지점에서 재개해 마지막 가중치, AdamW 상태, RNG, 언어별 누적 토큰과 CE 합계가 연속 실행과 일치했다. 합성 테스트 파일은 임시 디렉터리에서만 사용했다.
- 수정된 계획서 §4.1 기존 Decoder 행에 스케줄 검증 및 축소 재개 시험을 기록했다. 현재 전체 잠정 예산은 69–72 GPU시간이다. 11월 28일 03시부터 12월 1일 00시까지 약 69시간이므로 내부 목표는 준비·검수와 GPU 유휴 시간에 민감하다. 12월 2일을 예비일로 두고, 제출은 12월 9일 23:55 KST다.

Previous update: 2026-11-27 (KST). Vision B0 and its Ubuntu Pilot launcher are implemented. CPU model and manifest tests passed. ImageNet-100 materialization, RTX 5070 timing, training, and benchmarks are pending.

## 2026-11-28 02:22 KST — Vision 조합 및 DeiT 진입점 검증

`9603fc8`를 기준으로 C1–C4/G*의 VAL 선정 입력, 중복 구성 재사용 판별, 비증류 DeiT-S/16, 완료 체크포인트 요약·GPU forward 측정기를 추가했다. `analysis.vision_metrics`는 입력 run의 마지막 VAL 5,000장, 종료 step, 체크포인트 및 누적 patch 수를 확인한다. 최종 비교용 실측은 실제 완료된 run에서 수집한다.

- `OMP_NUM_THREADS=2 "$PY" -m unittest discover -s tests -v` GPU 진단 환경에서 20개 통과. `runs/decoder-check-20261128/vision-comparisons-tests.log`.
- timm 1.0.15 비증류 `deit_small_patch16_224(pretrained=False, num_classes=100)`의 고유 파라미터 **21,704,164개**. 합성 이미지 1장 BF16 forward/backward 성공. 모든 대안 축을 켠 Hybrid 조합도 출력 [1, 100], 유한 gradient 확인. `runs/deit-check-console-tuemzSte/console.log`. 이 조합은 모듈 검증용이며 VAL 선정 전이다.
- 체크포인트 없음. B0 100-step 실행은 ImageNet-100 준비 및 고정 환경 설치 후 시작한다.

## 2026-11-28 02:08 KST — RTX 5070 진단 통과

Ubuntu 26.04.1 사용 승인. NVIDIA 드라이버 595.99.02에서 GPU 장치가 열렸으며 기존 진단 환경(Torch 2.10.0+cu128)에서 native BF16 및 Window/Global Flash SDPA의 forward/backward가 통과했다. `nvidia-smi` 총 VRAM은 8,151 MiB이며 PyTorch가 보고한 가용 장치 용량은 8,082,096,128 bytes이다. GPU 진입 시 발견된 `SDPBackend` 문자열 인덱싱 TypeError를 속성 조회로 수정하고 테스트 19개 전체 통과, 생략 0개를 확인했다. 이 행은 진단 환경 측정이다.

- 기준 커밋 `e4f18a9`, 백엔드 수정 및 진단 요약은 이 변경 커밋에 포함. `results/rtx5070-preflight.json`.
- 명령 `bash scripts/run_logged.sh gpu-check ... -m training.environment`, `OMP_NUM_THREADS=2 bash scripts/run_logged.sh cuda-validation "$PY" -m unittest discover -s tests -v`. 환경과 재검증 로그는 `runs/gpu-check-console-7ZjZgrHM/environment.json`, `runs/cuda-validation-console-z92sNN8g/console.log`.
- 본 Pilot의 고정 Python 3.12 / Torch 2.7.1+cu128 환경 설치 및 ImageNet-100 revision `0519dc2f402a3a18c6e57f7913db059215eee25b` 준비 시작. `runs/python-setup-latest.log`, `runs/imagenet100-prepare-latest.log`. 아직 Pilot 체크포인트 없음.
- 연구계획서 3장의 기존 표에 7개 Vision 변형 파라미터 및 측정 GPU/VRAM 기록.

## 2026-11-28 00:46 KST — 공통 Decoder와 실행 로그

코드 커밋 `31ef361c98ba75d00c8182e13d3423648c4b28ac`. 참조 소스는 Motif `f2cad411`, router 초기화는 torchtitan v0.2.0이다. SuperBPE 학습은 upstream이 사용하는 tokenizers-superbpe `757f2a55`의 merge 재개 기능을 대상으로 한다.

| 단계 | 실행과 측정 | 근거 |
|---|---|---|
| B0 GPU Pilot 시도 | `bash scripts/run_logged.sh b0-pilot "$PY" -m training.vision --pilot-steps 100` 종료 1. CUDA 장치 접근 실패, BF16/SDPA 검증 전 종료. 실제 optimizer 0 step. | `runs/b0-pilot-console-tgBswG7U/console.log`, `runs/b0-pilot-20261127T154549Z-6dac7f35/environment.json`, 같은 디렉터리의 `error.txt`. 체크포인트 없음. |
| 전체 CPU 검증 | `OMP_NUM_THREADS=2 bash scripts/run_logged.sh validation "$PY" -m unittest discover -s tests -v` 실행. 19개 중 18개 통과, CUDA 1개 생략, 종료 0. | `runs/validation-console-D7HtgUEL/console.log` |
| CP-1/Alignment 구조 검증 | 실제 12-layer 모델을 사용한 CPU 합성 입력 검증. Decoder 161,542,936개, B0 VLM 177,772,184개, Alignment trainable 1,771,008개. 응답 target 2개, 54-position 문맥에서 모든 MoE 층의 routed assignment 108개. 동결 파라미터 gradient 0개, Connector clipping 전 norm 5.3880, 한 번의 가중치 갱신 확인. | `runs/decoder-check-20261128/alignment.json`, `tests/test_decoder.py` |
| 파라미터 분석 | `"$PY" -m analysis.parameters --output results/architecture-20261128`. instantiated 모델의 고유 파라미터 수와 top-2 구조에서 사용하는 파라미터 수를 집계. | `results/architecture-20261128/parameters.csv`, `vision-parameters.png` |
| Tokenizer, CP-1 및 CP-2~5 실행 코드 | tokenizer 학습·비교, packing, 100M target-token 학습기, 단계별 VLM 학습 및 이미지 응답 CLI 추가. CP-1의 5M 간격별 KO/EN 예산과 연속된 데이터 cursor, CP-5 동일 질문 순서·예산 검증. | 실제 말뭉치·이미지 manifest 준비, fork 기반 실제 tokenizer 학습, teacher 생성·사람 검수, GPU 학습·속도·평가 및 체크포인트 대기. |

`PY=/home/wang/alkong-yakkong-baseline/.venv/bin/python`은 로컬 진단에만 사용했다. 위 실험의 작업 루트는 `/home/wang/visual/Mini-Motif-VL`이다. 실시간 출력은 `tail -n 40 -F runs/live.log`, 특정 단계는 `runs/b0-pilot-latest.log` 또는 `runs/validation-latest.log`에서 확인한다. Python은 unbuffered 모드로 실행하며 표준출력과 stderr를 합쳐 보존한다. GPU가 노출된 세션과 승인된 학습 환경이 필요하다. 12월 1일 목표는 GPU 처리량 실측 전까지 판정 보류다.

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
| Decoder tokens (당시 계획 100M) | 당시 대기 | 현행 200M 예산은 위 11월 28일 기록 참조 |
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
| CP-1 Language | Common 200M decoder | — | Pending |
| CP-2 | Selected aligned VLM | — | Pending |
| CP-3 | Joint | — | Pending |
| CP-4 | Instruction SFT | — | Pending |
| CP-5-SFT | Matched-budget extra SFT | — | Pending |
| CP-5-KD | Matched-budget response KD | — | Pending |
| CP-6 | Optional CSAT/mock-exam domain adaptation | C4 CP-5 Full SFT + LoRA | Dataset and CPU checks complete, GPU Pilot pending |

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

## 2026-11-28 02:28 KST — Teacher 경로·고정 GPU 환경 검증

- `86a79fa` 기준 구현. Qwen3-VL-2B-Instruct revision `89644892e4d85e24eaac8bacfd4f463576704203`, BF16 native processor, greedy max_new_tokens 64. 캐시 재개, 형식별 원천 정답 대조, 자유형 사람 검수, 동일 과제 보충 및 두 CP-5 분기 공통 manifest 작성 경로 추가. Teacher 실제 응답 생성은 후보 이미지·질문 준비 후 실행.
- `python -m unittest discover -s tests -p test_teacher.py -v` 합성 검수 2개 통과. `runs/vlm-tools-console-ZjvFeIsf/console.log`에서 Transformers 4.57.1 및 Qwen3VL 클래스 import와 PyTorch 2.7.1+cu128 확인.
- 고정 Python 3.12.16 / PyTorch 2.7.1+cu128 / torchvision 0.22.1+cu128에서 native BF16 Flash SDPA의 window·global forward/backward 통과. `OMP_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -v`의 당시 19개 전체 통과. `runs/pinned-gpu-check-console-JPENtEoD/console.log`, 같은 디렉터리 `environment.json`.

## 2026-11-28 02:29 KST — 언어 데이터 누수 검사 입력 준비

`python -m data.benchmark_questions --output data-cache/benchmark-inputs`로 KoBEST Test 5개 과제, KMMLU Test 45개 분야, TextVQA·DocVQA VAL, K-MMBench dev의 입력을 수집했다. 중복을 제거한 정규화 문구 52,233개. SHA-256 `c9f0b3e6fb195c238051ec83929cea7362f8ac5ec96a1bba2036636367f765c6`. `results/benchmark-inputs.json`에는 버전·수량·해시만 저장했다. 로컬 원문 및 manifest는 `data-cache/benchmark-inputs/`, 실행 로그는 `runs/benchmark-inputs-console-B1DyRHuq/console.log`. CP-1 말뭉치 선별에 사용할 입력 준비 단계이다.

SuperBPE fork `757f2a55`의 Python 3.12 바인딩 빌드 성공. 로컬 C++ 컴파일러 설치 후 실패한 esaxx-rs 빌드를 재시도했다. 합성 문자열에서 1단계 96개 merge를 전부 상속하고 2단계 256개 merge로 확장, NFC round-trip을 확인했다. 로그 `runs/superbpe-build-console-tNaIl314/console.log`, `runs/superbpe-curriculum-check-console-ugVxcIG8/console.log`. 연구용 32K tokenizer 학습은 지정 말뭉치에서 별도 실행한다.

## 2026-11-28 02:35 KST — RTX 5070 Vision Pilot 및 Decoder 처리량

Ubuntu 26.04.1 LTS, GPU·드라이버·PyTorch 기록은 각 run의 `environment.json`과 `run.json` 참조. 학습 코드 `59153fe32bf04f7e42509b659a2719e68d5f4bfc`, Seed 42, Flash SDPA BF16, microbatch 16, 이미지 224, 100 optimizer steps, 1,600 이미지 노출, 313,600 patch tokens. 각 Pilot 마지막에 VAL 5,000장 전체 평가. Test 평가는 구조 선정 후 진행.

`python -m data.imagenet100 --output data-cache/imagenet100 --revision 0519dc2f402a3a18c6e57f7913db059215eee25b`. Train 30,000 / VAL 5,000 / Test 5,000, 선별 중 중복 이미지 5건 제외. 원본 revision·manifest SHA-256은 `results/vision-pilot-20261128/imagenet100-manifest.json`, 실행 로그는 `runs/imagenet100-prepare-console-rntxB8zu/console.log`.

| Pilot | Train CE (100 step 평균) | 최종 VAL CE | Top-1 | 학습 img/s | 학습 peak allocated GiB | 실험 경과 s | 10 epoch 환산 h |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 4.598457 | 4.579950 | 2.28% | 406.85 | 0.354 | 8.34 | 0.227 |
| A1 | 4.600313 | 4.589012 | 2.38% | 310.72 | 0.396 | 10.04 | 0.293 |
| R1 | 4.598438 | 4.580094 | 2.30% | 122.60 | 0.584 | 22.29 | 0.727 |
| R2 | 4.598379 | 4.580103 | 2.28% | 122.73 | 0.584 | 22.32 | 0.727 |

학습 처리량은 처음 10 step 제외. 10 epoch 환산은 학습 이미지 300,000장과 정기 VAL 20회 기준. 시작·체크포인트 저장 시간 제외. 실행 명령은 B0의 경우 `OMP_NUM_THREADS=2 bash scripts/run_b0_pilot.sh`, A1/R1/R2는 `OMP_NUM_THREADS=2 bash scripts/run_logged.sh <variant>-pilot .venv/bin/python -m training.vision --variant <variant> --pilot-steps 100`.

- **B0** · `runs/b0-launch-YXM2IUz1/console.log` · `runs/b0-pilot-20261127T173252Z-ef18c535/step-000100.pt` · SHA-256 `a5d97e6ea16c9e51b0de6de51aa781ca2e72c7531804b240ef3b3462ce32ecb4` · step별 로그 `runs/b0-pilot-20261127T173252Z-ef18c535/metrics.jsonl`.
- **A1** · `runs/a1-pilot-console-p2u1Lam9/console.log` · `runs/a1-pilot-20261127T173316Z-5606fe23/step-000100.pt` · SHA-256 `3636015c4a5b064d717aa01623fc544a0f79cab01b619ec138304193cd369764` · step별 로그 `runs/a1-pilot-20261127T173316Z-5606fe23/metrics.jsonl`.
- **R1** · `runs/r1-pilot-console-k9cJI4RM/console.log` · `runs/r1-pilot-20261127T173332Z-e8d7d053/step-000100.pt` · SHA-256 `2457133ead9dbdf271b56ee45814178e3dc8b3a1909ca9a6c7282e8f85684634` · step별 로그 `runs/r1-pilot-20261127T173332Z-e8d7d053/metrics.jsonl`.
- **R2** · `runs/r2-pilot-console-ODPqGyAv/console.log` · `runs/r2-pilot-20261127T173401Z-d4bd5d1f/step-000100.pt` · SHA-256 `03c7d0d543aa470e95f52973135d25efd734a968f559f8779ba9ed097715fd90` · step별 로그 `runs/r2-pilot-20261127T173401Z-d4bd5d1f/metrics.jsonl`.

동일 체크포인트로 `python -m analysis.vision_metrics --run <run> --checkpoint <run>/step-000100.pt --profile --output results/vision-pilot-20261128/<variant>.json` 실행. GPU 상주 합성 입력, batch 16, warmup 20 + 100회. 결과 JSON에 각 CUDA event 시간과 중앙값·p95·할당/예약 메모리·체크포인트 해시 포함. `python -m analysis.vision_curves --runs <B0> <A1> <R1> <R2> --output results/vision-pilot-20261128/curves`: 4개 실험 400개 학습 step·4개 VAL의 CE 원자료·도표. Google Docs §3.1 비고 및 §3.5 순전파 측정표에 반영.

`OMP_NUM_THREADS=2 .venv-tools/vlm-python/bin/python -m analysis.check_vision_flops`. 224×224 한 장에 대한 합성곱·행렬곱·QK/AV 기준 FLOPs를 PyTorch 연산 카운터와 대조했다. 내부 7종과 비증류 DeiT-S/16 모두 정수 단위 일치. `results/vision-costs/forward-flops.json`, `runs/vision-flops-console-DMkgIIha/console.log`.

`OMP_NUM_THREADS=2 bash scripts/run_logged.sh decoder-runtime .venv/bin/python -m analysis.decoder_runtime --output results/decoder-runtime-20261128.json`. 합성 512-token 입력으로 무작위 초기화 Decoder의 BF16 순전파·역전파·AdamW를 실행. Microbatch 1 × 누적 16, warmup 2 / 측정 3 update. 1,586.57 target tokens/s, 최대 할당 3.102 GiB. 100M 학습 17.51 h, VAL 20회 0.21 h 환산. `runs/decoder-runtime-console-2iBrVPfu/console.log`. 진단 가중치는 폐기함. 데이터 I/O·저장·bias update 등은 실제 CP-1 실행에서 정산한다.

12월 1일 내부 목표는 Vision과 Decoder의 단일 GPU 처리량 기준으로 접근 가능하다. Pilot 4종을 각각 10 epoch로 확장한 합산 추정 1.97 h, 공통 Decoder 17.72 h. 나머지 Vision 후보·정렬·Joint·SFT·Teacher 검수/KD·최종 평가 실측 전에는 전체 완료일을 확정할 수 없다. 학습 예산 유지. 본 비교 전 L1/L2 승인 대기.

## 2026-11-28 02:41 KST — 고정 평가 ID와 언어 채점기

- 기준 소스 `8006b9f`. `.venv/bin/python -m evaluation.benchmark_ids --inputs data-cache/benchmark-inputs --output data-cache/evaluation-ids`. KoBEST Test 4,561, KMMLU Test 45분야×40, TextVQA·DocVQA VAL 각 1,000, K-MMBench dev 4,329. 총 12,690개 row locator와 공식 ID 고정. `data-cache/evaluation-ids/questions.jsonl`, SHA-256 `0e9a70efe24b8aae2e223b0831df976aadbaf82f503547f8806931dd8f65e5df`. Seed·버전·수량은 `results/benchmark-selection.json`. `runs/benchmark-ids-console-91s5MetQ/console.log`.
- `python -m evaluation.check_language_templates --harness data-cache/lm-evaluation-harness/d6de81643928d653435c431bae19945d41d32520 --ids data-cache/evaluation-ids --sources data-cache/benchmark-inputs/sources`. 언어 6,361개 문항의 prompt, 모든 후보의 순서와 공백, 정답 라벨이 고정 harness의 YAML·Python 함수와 전부 일치. `runs/prompt-parity-console-KIhvEZ4J/console.log`.
- `python -m evaluation.language --inputs data-cache/benchmark-inputs --ids data-cache/evaluation-ids --checkpoint <CP-1 100M> --tokenizer <SuperBPE32K tokenizer.json> --output <run>`. 점수 산출은 실제 CP-1 완성 후. SQLite에 문항별 이어쓰기, 문맥 초과 sentinel −1, KoBEST 기존 라벨 macro-F1, HellaSwag 후보 문자 길이 acc_norm, KMMLU 분야 macro accuracy. `OMP_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -v`: 25개 통과. 최초 진단에서 평가용 tokenizer를 모듈 import 시 강제하던 문제를 score 실행 시 import로 수정. `runs/language-eval-tests-console-x6jKXnif/console.log`, `runs/evaluation-regression-console-kgoVGm1S/console.log`.
- 연구계획서 §3.6.4의 평가 재현 조건에 ID hash와 언어 evaluator 검증 결과를 기록했다.

## 2026-11-28 02:47 KST — Pilot 표현 분석, 고정 VAL 256장

- B0·A1·R1·R2 각각 초기 checkpoint 및 step 100, 총 8개. 각 모델의 8개 층 분석. Seed 42로 ImageNet-100 VAL에서 추출한 동일 256장 목록 `results/representation-pilot-20261128/val-ids.txt`, SHA-256 `6e3eeb4f26c6b50e41de6c2c1ec5931a3eed12c1f829c1cfcec7dc5fafc96b39`. 학습 코드 `59153fe`, 분석 기반 `962d446`. 8개 checkpoint 전체 경로와 SHA-256은 `results/representation-pilot-20261128/provenance.json`.
- `OMP_NUM_THREADS=2 .venv/bin/python -m analysis.vision_representations --checkpoint <run>/<checkpoint>.pt --output runs/representation-pilot-20261128/<variant>-<step>`. 이미지마다 196×384의 비중심화 hidden 행렬, FFN residual 후 block 출력, mHC 4개 stream 및 공통 평균 위치. Q/K/V·FFN 등의 weight rank, hidden spectral entropy·에너지 유효 rank, head별 정규화 attention entropy, τ=6 outlier를 계산했다. 실제 모델 BF16, 진단 attention FP32, Gram 고유값 FP64. 합성 검증에서 명시적 맵으로 global·window·차분 attention 순전파 재구성. `runs/representation-tests-latest.log`, 개별 실험 로그 `runs/b0-pilot-representations-latest.log` 및 `runs/<variant>-<step>-representations-latest.log`.
- 100-step L8 hidden stable rank는 B0 1.60170, A1 1.54244, R1 1.60109, R2 1.60065. 학습 초반 상태 진단에 해당한다. 구조 선정에는 동일 10-epoch 예산의 VAL 결과를 사용한다. 계획서 §3.3–3.4에 Pilot으로 표기했다.
- `python -m analysis.representation_figures --root runs/representation-pilot-20261128 --output results/representation-pilot-20261128 --title 'Vision pilot · 256 validation images'`. `weights.csv` 544행, `hidden.csv` 64행, `attention.csv` 96행, rank·entropy·outlier 그래프 3종. 원시 spectrum 및 전체 측정 수치는 각 로컬 run의 `singular-values.npz`와 `summary.json`. 그래프 로그 `runs/pilot-representation-figures-console-Hgr0aKZK/console.log`.

## 2026-11-28 02:52 KST — 외부 모델 실물 검증 및 VLM 평가 코드

- 기준 소스 `c1699e2`. `.venv-tools/vlm-python/bin/python -m evaluation.reference_models --output results/native-reference-models.json`. SmolVLM-256M-Instruct `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` 및 Qwen3-VL-2B-Instruct `89644892e4d85e24eaac8bacfd4f463576704203`의 native checkpoint, tokenizer, processor를 내려받아 원격 Git blob/LFS 해시와 대조했다. 로컬 Hugging Face cache 경로는 `runs/reference-download-console-l0dsjIZv/console.log`, 경량 파일별 해시 목록은 `results/native-reference-models.json`.
- `OMP_NUM_THREADS=2 .venv-tools/vlm-python/bin/python -m evaluation.check_references --output results/native-inference-20261128.json`. 256×192 합성 빨간 사각형에 greedy CUDA 추론. SmolVLM은 “Red.”, Qwen Teacher는 “red”와 EOS 출력. SmolVLM 256,484,928 params, 13×512×512 프레임·832 visual tokens·총 입력 879, peak allocated 900,769,792 bytes. Teacher 2,127,532,032 params, peak allocated 4,282,674,176 bytes. `runs/reference-inference-console-Q0pexduR/console.log`. 연구용 KD 응답 생성과 공식 벤치마크 점수는 이후 실제 고정 입력으로 실행한다.
- `evaluation.visual`은 4종 Student checkpoint 또는 native SmolVLM을 같은 6,329개 이미지 문항에서 평가하는 진입점이다. CUDA 장애는 해당 문항에서 중단한 뒤 SQLite로 재개. 문맥 초과 및 빈 답은 분모에 포함. K-MMBench 공식 한국어 템플릿, lmms-eval `757f01500c77fd9043611bcea6ad8b012579426b`의 static extraction, 원 질문 전 회전 정답 조건. TextVQA는 고정 EvalAIAnswerProcessor 및 10인 consensus, DocVQA는 ANLS. 초기 fixture에서 2지선다의 빈 C/D 컬럼을 복원해 공식 static scorer와 호환시켰다. `OMP_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -v` 32개 통과. `runs/visual-eval-tests-console-KZhanTSr/console.log`.
- 환경: 모델·채점 실행은 Python 3.12.16, PyTorch 2.7.1+cu128, Transformers 4.57.1, loguru 0.7.3. `python -m evaluation.visual --smol --data data-cache/visual-benchmarks --references data-cache/lmms-eval --output <run>`; Student는 `--smol` 대신 `--checkpoint <CP> --tokenizer <tokenizer.json>` 사용. 연구계획서 §3.6.3–3.6.4에 실측 파라미터와 native processor 점검값을 기록했다.

## 2026-11-28 02:58 KST — 멀티모달 외부 평가 이미지 및 학습 자료 준비

- 기준 소스 `9c1122c`. `.venv-tools/vlm-python/bin/python -m evaluation.prepare_visual --ids data-cache/evaluation-ids --sources data-cache/benchmark-inputs --output data-cache/visual-benchmarks`. 공식 TextVQA VAL 전체 5,000, DocVQA VAL 전체 5,349, K-MMBench dev 전체 4,329에 대해 RGB 해시·원천 그룹 수집. TextVQA 이미지 사본의 문항 ID·이미지 ID·질문·정답을 공식 annotation과 대조. 학습 자료와 대조할 그룹/RGB 고유 쌍 5,616개.
- 실제 평가 입력은 고정 ID의 6,329문항과 고유 이미지 2,725장. K-MMBench는 회전 4,329행, 원 질문 그룹 1,164개. 전체 manifest SHA-256 `bd93c8ee80a4efba1e4eeb9480019100b14cb348723dcb5cbe1df34d6855394c`, 누수 대조 manifest SHA-256 `ca9948c0ee4e4ce2731f279b7200f334a8ec36cdd59926bd03764cd9d24e8ddb`. 모든 평가 이미지 경로 확인. 원자료는 `data-cache/visual-benchmarks/`, 경량 metadata는 `results/visual-benchmark-inputs.json`, 로그 `runs/benchmark-images-console-c2qon2ry/console.log`. 외부 모델과 Student의 벤치마크 점수는 선정 후 실행한다.
- ETRI 157,700개 annotation과 COCO 원본 이미지 ID 81,463개 확인. `python -m data.etri_images --output data-cache/coco2017 --count 10700`으로 COCO train2017 원본 이미지 점진 캐시 수행. `runs/etri-coco-images-console-3oWs0mfN/console.log`. Ko-COCO BAL 및 Cauldron 3종에서 고정 revision의 원본 이미지/질문 인덱싱 시작. `python -m data.multimodal_pool --database data-cache/mm-source-pool/examples.sqlite --corpus <captions|vqav2|textvqa|docvqa> --minimum-groups <원천 행 예산>`. `runs/multimodal-pool-latest.log`, `runs/mm-pool-<corpus>-latest.log`. 향후 실제 tokenizer의 512 위치 한도를 검사한 뒤 단계별 학습 split 확정.
- `data.prepare_multimodal`은 COCO ID 및 decoded RGB 연결 성분으로 외부 holdout과 내부 VAL/Test를 분리하고, 이미지별 최초 독립 ETRI 문답쌍·지정 캡션 필드·공통 stage quota를 적용한다. Teacher 후보에서 CP-4 질문 제외. 합성 데이터로 간접 중복과 split 격리 회귀 테스트 2개 통과. 실제 CP-4/CP-5 학습 및 Teacher 후보 검수는 준비 단계 이후 수행.

## 2026-11-28 03:04 KST — CUDA 연산 진단과 참조 tokenizer

- `python -m analysis.kernel_profile --checkpoint runs/b0-pilot-20261127T173252Z-ef18c535/step-000100.pt --output results/vision-pilot-20261128/b0-operator-profile.json`. B0 Pilot BF16, batch 16, 실제 레이어 입력에서 독립 연산을 warmup 20회 후 100회 측정. 중앙값 L7 Window Attention 528.75 µs, L8 Global Attention 477.74 µs, FFN 337.04 µs, residual add 36.83 µs. CUPTI 12.8.57의 cuptiProfilerInitialize가 코드 2(INVALID_DEVICE)를 반환했고 CUDA kernel trace 수는 0이었다. 개별 kernel 시간·DRAM bytes·AI는 N/A. `runs/b0-operator-profile-console-ViUV7gHG/console.log`, 연구계획서 §3.5 반영.
- `python -m tokenizer.reference --output results/motif-tokenizer-reference.json`. Motif-3 공식 tokenizer revision `2ed2ed5cfabffa10fdabb2fc0d0288f8e6de893a`, SHA-256 `956d8a693e0ede5283c803aba3fe1d4b46b202d9faac007f947c6f5b61ce7864`, 실제 vocab 220,160개. 한·영 합성 공백/개행 복원 점검 통과. `runs/motif-tokenizer-console-koFAyJof/console.log`. 고정 한·영 각 1,000문서 BPT/TPC·복원·처리량 비교는 별도 실행.

## 2026-11-29 18:36 KST — Decoder 180M 정기 VAL

- Step 22,032, 고정 VAL 한국어 350,000 / 영어 150,000 targets. Task CE 4.714820, 한국어 4.612910, 영어 4.952612, auxiliary loss 0.00172535.
- CP-0 기록부터 VAL 종료까지 31.101시간, 직전 10M 구간 1.777시간. 학습 커밋 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`, 명령 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`. 로그 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`, 마지막 저장 `runs/cp1-language-299ca2b2f83b/cp-1-language-150m.pt` (SHA-256 `a32b905e2efed18266cdfa6b01ba1777bdb93b2b2c9c7b6f616fef2efe7ebd1c`). [누적 검증표](results/language-validation-200m.csv) · [실측 근거](results/language-milestones-180-200m.json)

<!-- cp1-language-val-180000000-1e6570648da88a638c02db96fee4b1b51fe1dc2a-2026-11-29T09:36:19.284534+00:00 -->

## 2026-11-29 20:19 KST — Decoder 190M 정기 VAL

- Step 23,256, 고정 VAL 한국어 350,000 / 영어 150,000 targets. Task CE 4.706505, 한국어 4.604557, 영어 4.944386, auxiliary loss 0.00172649.
- CP-0 기록부터 VAL 종료까지 32.824시간, 직전 10M 구간 1.723시간. 학습 커밋 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`, 명령 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`. 로그 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`, 마지막 저장 `runs/cp1-language-299ca2b2f83b/cp-1-language-150m.pt` (SHA-256 `a32b905e2efed18266cdfa6b01ba1777bdb93b2b2c9c7b6f616fef2efe7ebd1c`). [누적 검증표](results/language-validation-200m.csv) · [실측 근거](results/language-milestones-180-200m.json)

<!-- cp1-language-val-190000000-1e6570648da88a638c02db96fee4b1b51fe1dc2a-2026-11-29T11:19:42.993998+00:00 -->

## 2026-11-29 22:03 KST — Decoder 200M 정기 VAL

- Step 24,480, 고정 VAL 한국어 350,000 / 영어 150,000 targets. Task CE 4.702845, 한국어 4.601250, 영어 4.939899, auxiliary loss 0.00172688.
- CP-0 기록부터 VAL 종료까지 34.551시간, 직전 10M 구간 1.727시간. 학습 커밋 `1e6570648da88a638c02db96fee4b1b51fe1dc2a`, 명령 `.venv/bin/python -m training.language --data data-cache/language-packed-200m --routing configs/language/motif-routing.json`. 로그 `runs/cp1-language-299ca2b2f83b/metrics.jsonl`, 마지막 저장 `runs/cp1-language-299ca2b2f83b/cp-1-language-200m.pt` (SHA-256 `80694de5de661f60cd3f7c4c3771e4458c56c5607c6660623eb5311453884e69`). [누적 검증표](results/language-validation-200m.csv) · [실측 근거](results/language-milestones-180-200m.json)

<!-- cp1-language-val-200000000-1e6570648da88a638c02db96fee4b1b51fe1dc2a-2026-11-29T13:03:21.006665+00:00 -->

- 최종 학습량은 한국어 140M, 영어 60M이었다. 7개 정기 체크포인트를 원시 로그 SHA-256과 대조했다. [전체 24,480 updates 손실 곡선](results/language-loss-200m/loss.png) · [10M 단위 가중평균](results/language-loss-200m/interval-ce.csv). 190M–200M Train CE 4.774953. 22:04 KST에 C4 Alignment의 실제 optimizer step 8을 확인했다. 실행 명령은 `bash scripts/run_alignment_to_teacher.sh`, 로그는 `runs/vlm-series-20261128/alignment-c4/cp-2-3ece3bc89c1d/metrics.jsonl`이다.

## 2026-11-29 22:07 KST — C4 Alignment 첫 50 updates 및 일정 추정

- 학습 소스 `9ca2c8364e78f214a614fc893c4fefe533d43403`. 명령 `.venv-tools/vlm-python/bin/python -m training.multimodal --stage alignment --data data-cache/multimodal --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --runs runs/vlm-series-20261128/alignment-c4 --vision runs/c4-full-20261128T001549Z-45f517c8/cp-1-vision-c4.pt --language runs/cp1-language-299ca2b2f83b/cp-1-language-200m.pt`. 로그와 중간 체크포인트는 `runs/vlm-series-20261128/alignment-c4/cp-2-3ece3bc89c1d/{metrics.jsonl,step-000063.pt}`에 있다. 두 부모 체크포인트와 Train/VAL manifest 해시를 대조했다. [원시 로그 구간 SHA-256 및 실측](results/alignment-c4-first50.json)
- C4 첫 50 updates(800장, 응답 10,056 targets)에서 학습 2.728초/update, 5.87장/초, 73.73 targets/초, PyTorch 최대 allocated/reserved VRAM 1.178/1.215 GiB를 측정했다. 63번째 update의 첫 Caption VAL CE는 5.549115였다. 검증 28.26초와 저장·해시 확인 0.65초를 20회로 환산하면 C4는 약 66.5분이다. 처리량의 분모는 50개 update의 동기화된 학습 시간 합계 136.390초다. 추정식은 1,250 × 평균 학습 초/update + 20 × 첫 검증·저장 경과시간이며 시작·후처리 시간은 제외했다.
- C4와 같은 속도라면 세 후보 정렬은 약 3시간 19분으로 11월 30일 01:23 KST 전후 종료 예상이다. 이후 12월 1일 말까지 약 46시간 37분, 12월 2일 말까지 약 70시간 37분이 남는다. Joint·SFT, Teacher 생성 및 사람 검수, CP-5와 최종 평가의 실측에 따라 전체 완료 전망을 갱신한다.

## 2026-11-29 23:09 KST — C4 Alignment 1 epoch 완료

- 22:03:59~23:09:07 KST, 실행 경과 65분 08초. 20,000장, 응답 253,497 targets, 1,250 updates. 20번째 최종 Caption VAL CE 4.786977, 한국어 4.835481(4,317 targets), 영어 4.685382(2,061 targets). [결과](results/vlm-20261128/alignment-c4.json) · [손실 곡선](results/vlm-20261128/curves/alignment-c4/loss.png).
- 학습 소스 `9ca2c8364e78f214a614fc893c4fefe533d43403`. 명령 `/home/wang/visual/Mini-Motif-VL/.venv-tools/vlm-python/bin/python -m training.multimodal --stage alignment --data data-cache/multimodal --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --runs runs/vlm-series-20261128/alignment-c4 --vision runs/c4-full-20261128T001549Z-45f517c8/cp-1-vision-c4.pt --language runs/cp1-language-299ca2b2f83b/cp-1-language-200m.pt`. 로그 `runs/vlm-series-20261128/alignment-c4/cp-2-3ece3bc89c1d/metrics.jsonl`, 최종 체크포인트 `runs/vlm-series-20261128/alignment-c4/cp-2-3ece3bc89c1d/cp-2.pt`, 확인한 SHA-256 `e960f353446d223a37a658eaf022169c6b12d6f124c4384bed9e334a21ad109a`. G*에서 같은 Train·VAL 목록, 표본 순서, Connector 초기값, LR 스케줄로 학습이 시작되어 23:10 KST에 step 18을 확인했다. 최종 구조 선정은 세 후보 완료 후 진행한다.

## 2026-11-30 00:13 KST — G* Alignment 1 epoch 완료

- 11월 29일 23:09:09부터 11월 30일 00:13:30 KST까지 64분 21초. 캡션 20,000개, 응답 253,497 targets, 1,250 updates. 최종 Caption VAL CE 4.792211, 한국어 4.838904(4,317 targets), 영어 4.694407(2,061 targets). C4와 비교해 CE가 0.005233 높았다. 두 후보의 학습·검증 목록, 표본 순서, Connector 초기값과 LR 스케줄이 일치했다. B0의 실제 학습 로그는 `runs/vlm-series-20261128/alignment-b0/cp-2-d879191ded99/metrics.jsonl`에 기록 중이다.
- 소스 `6a48914aaff9a2985e1efc41bf6550a842049ecc`. 명령 `/home/wang/visual/Mini-Motif-VL/.venv-tools/vlm-python/bin/python -m training.multimodal --stage alignment --data data-cache/multimodal --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --runs runs/vlm-series-20261128/alignment-gstar --vision runs/gstar-full-20261128T012659Z-eaad590a/cp-1-vision-gstar.pt --language runs/cp1-language-299ca2b2f83b/cp-1-language-200m.pt`. 로그 `runs/vlm-series-20261128/alignment-gstar/cp-2-fdfe707b3f75/metrics.jsonl`, 체크포인트 `runs/vlm-series-20261128/alignment-gstar/cp-2-fdfe707b3f75/cp-2.pt`의 SHA-256 `f7de0051549e80f15257f822149c5f2e7c2872964e05400fd6ab0465adbc5fd7`을 대조했다. [최종 결과](results/vlm-20261128/alignment-gstar.json) · [손실 곡선](results/vlm-20261128/curves/alignment-gstar/loss.png).

## 2026-11-30 01:13 KST — B0 Alignment 완료 및 C4 선정

- B0는 00:13:32~01:13:28 KST, 59분 56초 동안 캡션 20,000개, 응답 253,497 targets로 1,250회 업데이트했다. 최종 Caption VAL CE 4.798284, 한국어 4.846015(4,317 targets), 영어 4.698307(2,061 targets). [결과](results/vlm-20261128/alignment-b0.json) · [곡선](results/vlm-20261128/curves/alignment-b0/loss.png).
- 소스 `0be670df2f083d3e418cd139638c47d98534f2f9`. 명령 `/home/wang/visual/Mini-Motif-VL/.venv-tools/vlm-python/bin/python -m training.multimodal --stage alignment --data data-cache/multimodal --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --runs runs/vlm-series-20261128/alignment-b0 --vision runs/b0-full-20261127T191253Z-cbf37dd3/cp-1-vision-b0.pt --language runs/cp1-language-299ca2b2f83b/cp-1-language-200m.pt`. 로그 `runs/vlm-series-20261128/alignment-b0/cp-2-d879191ded99/metrics.jsonl`, 최종 체크포인트 `runs/vlm-series-20261128/alignment-b0/cp-2-d879191ded99/cp-2.pt`, SHA-256 `75f320d519cfd61a13615eafb6296bcc8a33a57df79972e8adb213bf19a028c8`.
- 세 후보의 토큰 예산, Train·VAL 목록, 표본 순서, Connector 초기값 및 LR 스케줄을 대조했다. 공통 Caption VAL 500개의 최종 CE는 C4 4.786977, G* 4.792211, B0 4.798284다. 최저 CE인 [C4를 선정](results/vlm-20261128/alignment-selection.json)해 Joint 10K·1 epoch(625 updates)를 시작했다. Joint 부모 SHA-256은 C4 CP-2의 `e960f353446d223a37a658eaf022169c6b12d6f124c4384bed9e334a21ad109a`과 일치한다. 실제 Joint 로그 `runs/vlm-series-20261128/joint-c4/cp-3-8966ae4442e4/metrics.jsonl`.

## 2026-11-30 02:49 KST — CP-3 Joint 1 epoch 완료

- C4, 10,000표본, 응답 236,080 targets, 625 updates. 실행 01:13:29~02:49:02 KST(95분 33초). 마지막 공통 내부 VAL 1,000표본의 응답 토큰 CE 3.731075. [과제별 CE와 분모](results/vlm-20261128/joint-c4.json) · [곡선](results/vlm-20261128/curves/joint-c4/loss.png).
- 소스 `62a175231c57b711efe466f3eae8258052e2f7b1`. 명령 `/home/wang/visual/Mini-Motif-VL/.venv-tools/vlm-python/bin/python -m training.multimodal --stage joint --data data-cache/multimodal --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --runs runs/vlm-series-20261128/joint-c4 --parent runs/vlm-series-20261128/alignment-c4/cp-2-3ece3bc89c1d/cp-2.pt`. 로그 `runs/vlm-series-20261128/joint-c4/cp-3-8966ae4442e4/metrics.jsonl`. 최종 체크포인트 `runs/vlm-series-20261128/joint-c4/cp-3-8966ae4442e4/cp-3.pt`, SHA-256 `26b09b5fa7c13460b6911258b4a49f0294d6347d7d70c7c13438b32b9f63eec0`. 이 파일을 부모로 사용하는 CP-4 Instruction SFT 10K의 실제 학습 로그는 `runs/vlm-series-20261128/sft-c4/cp-4-4d78e154b80c/metrics.jsonl`이다.

## 2026-11-30 04:24 KST — CP-4 Instruction SFT 1 epoch 완료

- C4, 10,000표본, 응답 606,541 targets, 625 updates. 실행 02:49:03~04:24:48 KST(95분 45초). 첫 업데이트 시작부터 마지막 체크포인트 기록까지 1.594 GPU h, 최대 할당 3.451 GiB. 공통 내부 VAL 1,000표본(21,675 targets)의 CE 3.603278. CP-3보다 0.127797 감소했다. 한국어 VQA CE는 3.780877에서 3.331204로 감소했고 나머지 다섯 과제의 CE는 상승했다. [과제별 결과](results/vlm-20261128/sft-c4.json) · [곡선](results/vlm-20261128/curves/sft-c4/loss.png).
- 소스 `92d8d63943c42f2556354ee365a989e32fa4d9d7`, 명령 `/home/wang/visual/Mini-Motif-VL/.venv-tools/vlm-python/bin/python -m training.multimodal --stage sft --data data-cache/multimodal --tokenizer data-cache/tokenizers-200m/super32/tokenizer.json --runs runs/vlm-series-20261128/sft-c4 --parent runs/vlm-series-20261128/joint-c4/cp-3-8966ae4442e4/cp-3.pt`. 원시 로그 `runs/vlm-series-20261128/sft-c4/cp-4-4d78e154b80c/metrics.jsonl`, 체크포인트 `runs/vlm-series-20261128/sft-c4/cp-4-4d78e154b80c/cp-4.pt`, SHA-256 `2038118b3db0b3db886f48b713ee9d5e06915a9dd09aaa25dcbf6db3e1557c06`.
