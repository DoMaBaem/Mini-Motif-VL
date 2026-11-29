# 연구계획서·구현·실행 기록 대조

이 문서는 수정 전 입력과 구현을 점검한 기록이다. 이후 승인된 기준의 [교정 결과](../EXPERIMENT_STATUS.md)와 [수정 후 실데이터 재검사](protocol-inputs-corrected-20261129.json)를 함께 참조한다.

2026-11-29 KST. 검토 기준은 GitHub `main`의 `490e5cd12f1eeae110171c2b0e68437dc1c2569a`와 당시 [Google 연구계획서](https://docs.google.com/document/d/1Pz29BPBFuvi40DFzrqL5UWG7N59czNQ2zUftlitu32E/edit)다. 실제 학습 manifest, 고정 평가 입력, 학생 SuperBPE 32K, 실행 중인 CP-1 로그와 Vision 결과를 대조했다. 외부 평가 입력 검사는 모델 예측을 생성하거나 Test 점수를 산출하는 과정 없이 CPU에서 수행했다.

## 후속 학습과 평가 전에 해결할 사항

### 1. VQA 질문 뒤에 붙은 응답 지시문이 중복 검사를 통과한다

계획 §2.5.4와 §2.5.7은 외부 평가 이미지·문항을 학습에서 제외한다. Cauldron 원천에는 질문 다음 줄에 짧게 답하라는 지시가 붙은 행이 있다. 생성기와 검증기는 양쪽 모두 지시문을 포함한 전체 문자열을 외부 질문 목록과 비교한다. 그래서 기존 검증을 통과한 manifest에도 아래 행이 남았다. [원천 처리](../data/multimodal_pool.py) · [분할](../data/mm_partition.py) · [검증](../scripts/verify_multimodal_inputs.py)

| 대조 범위 | Joint 10K | SFT 10K | Teacher 최초 2K | 예비 14,265 | 내부 VAL 1K | 내부 Test 1K |
|---|---:|---:|---:|---:|---:|---:|
| 두 줄 입력의 첫 줄이 프로젝트의 외부 질문 차단 목록과 일치 | 326 | 303 | 61 | 710 | 35 | 28 |

NFC·casefold·공백 통합은 기존 코드와 동일하게 적용했다. 원래 두 줄 전체로는 위 여섯 목록 모두 일치가 0건이었다. 내부 VAL/Test 수치는 평가 목록 사이의 질문 중복이다. 질문 본문 일치만으로 외부 이미지나 정답까지 같은 샘플이라고 판정할 수 없다. 별도로 최초 Teacher 후보와 SFT의 동일 이미지·질문 중복은 이 검사에서 0건이었고, 예비에는 지시문만 바뀐 동일 이미지·질문이 1건 있었다. 이는 §2.5.7의 CP-4 SFT 미사용 조건에 직접 해당한다.

기존 학습용 prompt는 보존하고 중복 검사에 사용할 원천 질문을 별도로 추출해야 한다. 지시문의 위치와 종류를 확인해 도입한 뒤, 같은 과제·수량·seed·이미지 그룹 배제 조건으로 해당 목록을 다시 고정하고 별도 검사로 검증해야 한다. Caption 전용 Alignment 20K와 Caption VAL 500에는 이 VQA 지시문 문제가 적용되지 않는다. VLM 학습이 시작되기 전에 공통 평가 manifest도 함께 고정하는 편이 후보 비교의 이력을 명확하게 유지한다.

### 2. CP-5 수량·객관식 응답이 계획상의 정답 대조를 거치지 않을 수 있다

계획 §2.5.7은 OCR·수량·객관식에 정규화 일치를 요구한다. 분할기는 원천 정답에 `isdecimal()`을 적용해 `5.` 같은 응답을 자유형으로 보내고, 객관식을 뜻하는 `choice`를 부여하는 분기도 없다. 최초 후보 2,000건의 태그는 자유형 1,600건과 OCR 400건이다. 영어 질문이 `How many `로 시작하고 답이 숫자와 선택적 문장부호로만 이루어진 경우에 한정해도 최초 후보 24건, 예비 304건이 자유형이다. 이 태그에서는 원천 답과 Teacher 답이 달라도 사람 승인 경로로 진입한다. 실제 Teacher 최종 응답쌍은 생성 전이다. 원천 문항 유형, 문장부호와 단위를 포함한 답 정규화, 자동 일치 필수 조건을 먼저 검증해야 한다. [분할](../data/mm_partition.py) · [Teacher 검수](../data/teacher.py)

### 3. KoBEST HellaSwag 51문항에서 실제 채점 입력 문자열이 달라진다

계획 §2.8.3은 공식 질문과 모든 후보를 온전히 입력하도록 한다. 코드가 prompt와 prompt+후보를 따로 인코딩한 다음, 앞쪽의 토큰 **개수**로 뒤쪽을 자른다. SuperBPE가 경계를 가로질러 병합한 경우에는 두 조각을 연결해도 원래의 질문·후보가 복원되지 않는다. 공식 템플릿 문자열 대조 시험은 토큰 연결 전까지만 검사한다. [채점기](../evaluation/language.py) · [템플릿 검사](../evaluation/check_language_templates.py)

고정 KoBEST·KMMLU 6,361문항, 17,322개 후보를 전수 대조했다. 같은 공식 문자열 전체를 한 번에 인코딩 후 디코딩한 값을 기준으로 썼다. KMMLU 7문항의 28개 후보에서 관측된 Unicode NFC 정규화는 기준과 채점 입력 양쪽에 동일하게 적용됐다. HellaSwag 500문항 중 51문항(10.2%), 후보 54개에서 디코딩한 문자가 실제로 바뀌었다. 모두 512 위치 안에 들어왔고 다른 과제에서는 같은 문제가 0건이었다. 수정 시 질문과 후보의 문자 보존뿐 아니라 경계 토큰의 log-likelihood를 어느 쪽에 귀속하는지도 명시하고 전수 검사해야 한다. 실제 점수에 미칠 방향이나 크기는 아직 측정할 수 없다.

## 사용자 확인이 필요한 계획 문구

- **‘기존 Train 그룹’의 범위(§2.5.7).** Alignment·Joint·SFT의 실제 학습 목록에 한 번이라도 등장한 이미지 그룹을 기준으로 잡으면 최초 후보 555/2,000개, 예비 4,856/14,265개가 밖에 있다. 공개 원천의 Train 분할 전체를 뜻하면 이 수치만으로는 위반을 판정할 수 없다.
- **‘동일 신규 2K 질문’의 범위(§2.5.3, §2.5.7).** 최초 후보 중 225개는 Joint와 이미지 그룹·정규화한 전체 질문이 같다. 최초 후보 생성은 SFT 질문을 제외하고, 별도로 만든 예비는 Joint까지 제외한다. ‘신규’가 CP-4의 SFT 단계 미사용을 뜻하는지, CP-4가 이전 Joint에서 본 질문까지 제외하는지에 따라 보충해야 할 범위가 달라진다. [분할](../data/mm_partition.py) · [후보 자격 확인](../data/teacher.py)

## 지표·재개·문서의 차이

| 계획 또는 의도 | 현재 구현·기록 | 영향과 교정 시점 |
|---|---|---|
| §2.4.1 구간 평균 Train CE와 원시값 구분 | CP-1 곡선은 매 step CE를 그대로 그린다. CP-2~5 결과 수집도 구간 평균을 산출하지 않는다. 원시 로그의 CE와 step별 유효 target 또는 누적 target 차분으로 복원 가능하다. [CP-1 곡선](../analysis/language_curves.py) · [VLM 학습 로그](../training/multimodal.py) | 원시값을 유지하고 구간별 유효 target 가중 평균을 추가할 수 있다. 기존 LM 재학습은 필요하지 않다. |
| §2.6.5 mHC stream 및 pre/post-mapping 관측 위치 | 표현 분석은 블록의 FFN residual 이후 stream별·평균 outlier를 측정한다. Attention 입력 hook은 entropy 전용이다. [표현 분석](../analysis/vision_representations.py) | 기존 R1/R2 체크포인트로 mapping 전·후 측정을 보완할 수 있다. |
| §3.5 VLM 생성 비용 및 §2.8 평가 재현 조건 | Student 데모·외부 평가 정상 행에 입력/출력 길이는 있으나 생성 latency 및 GPU 메모리 분리 측정이 없다. 문맥 초과로 반환되면 행에서 processor 상세도 사라진다. Teacher 생성 시간·메모리는 별도로 기록한다. [생성](../demo/generate.py) · [외부 평가](../evaluation/visual.py) · [SmolVLM](../evaluation/smolvlm.py) | 최종 평가 전에 측정 구간과 반복 조건을 고정하고 초과 행에도 가능한 입력 정보를 저장해야 한다. |
| 중단 후 같은 실험 재개와 CP-5 통제 | VLM 재개는 결과 문서만 커밋해도 달라지는 HEAD를 포함해 설정 전체가 일치해야 한다. 중단된 run 디렉터리가 있으면 대기열은 수동 재개를 요구한다. CP-5가 이미 완료된 분기를 재사용할 때 마지막 비교는 target 합계만 검사한다. [학습](../training/multimodal.py) · [대기열](../scripts/run_vlm_series.py) | 체크포인트 부모·모델 코드·manifest·기존 로그의 연결을 검증해야 한다. CP-5 두 분기는 같은 질문 목록 해시와 순서를 확인해야 한다. 재개 실패나 CP-5 데이터 교체가 실제 발생한 기록은 없다. |
| 최종 평가 완료 판정 | 내부 Test와 외부 평가 summary를 최종 경로에 쓰고, 상위 실행기는 다음 실행에서 파일 존재 여부로 해당 평가를 건너뛴다. 연산자 profile은 내용과 체크포인트를 검사한다. [실행기](../scripts/run_final_evaluation.py) · [내부 평가](../evaluation/internal.py) · [언어 평가](../evaluation/language.py) | 저장 중 종료되면 불완전한 JSON이 완료로 취급될 수 있다. 임시 파일 기록 후 교체하고 기존 결과의 해시·분모·완료 여부를 재검증해야 한다. 최종 평가 실측은 대기 중이다. |
| 문서의 실측 상태 | 계획 §4.1 ‘본학습 실측은 대기 중’은 같은 문서의 160M VAL 기록과 충돌한다. §3.7 그림 5 ‘미측정’은 바로 위의 8개 실측 행 및 저장된 PNG와 충돌한다. [Tokenizer 그림](tokenizer-comparison-200m.png) | 40시간 잠정 예산과 당시 100M 진단 이력을 보존하면서 현재 표기만 갱신할 수 있다. §3.5 F1/F2에는 별도 10-epoch forward 실측이 있어 Pilot과 측정 시점을 구분해 수록할 수 있다. |

계획 §2.4.2는 MoE router에서 공식 초기화 함수를 호출한다고 서술한다. 실제 Decoder는 `trunc_normal_`을 직접 호출한다. 이는 구현 경로 설명의 차이이며 초기화 수치가 다르다는 증거는 없다. [Decoder](../models/decoder.py)

## 대조 결과가 일치한 부분

- Vision 13개 본학습 모두 1–18,750 step, 모델별 5,000장 VAL 20회가 원시 로그에 있다. 최종 후보 목록은 C4·G*·B0다. [선정 근거](vision-full-20261128/selection-finalists.json)
- LM 데이터는 Train 140M KO + 60M EN, VAL/Test 각각 350K KO + 150K EN이다. 200M 전체 학습의 5% warmup(1,224 updates)과 cosine, 10M 간격 VAL, 10/20/50/75/100/150/200M 저장 설정이 일치한다. 16:49 KST에 원시 Train 로그가 170M(step 20,808)에 도달했고 150M까지의 보존 대상 체크포인트 6개가 디스크에 있었다. [토큰 예산](language-budget-200m.json) · [packing](language-packed-200m.json)
- Layer 1 dense, Layer 2의 2.4e-4, Layer 3–5의 2e-4, Layer 6–12의 1e-4, bias 갱신률 1e-3과 별도 task CE·auxiliary·라우팅 통계가 구현됐다. 기존 공식 커널 대조는 CPU Triton 인터프리터의 합성 입력에서 목적함수 절대차 0, router gradient 최대 절대차 약 9.1e-13을 기록했다. [공식 커널 대조 결과](motif-routing-parity.json)
- VLM 정상 실행 경로는 Alignment 20K·1,250 updates, Joint/SFT 각각 10K·625 updates를 사용한다. 후보 간 Alignment의 데이터·초기 Connector·LR 이력을 비교한다. 동일한 paired manifest를 쓰면 CP-5 두 분기는 같은 질문 순서에서 더 작은 유효 target 예산으로 맞추고 마지막 초과분을 마스킹한다. 이는 코드 대조 결과이며 후속 학습 결과는 아직 없다. [학습 단계](../configs/multimodal/stages.json) · [노출 순서와 마스킹](../data/multimodal.py)

CPU 단위 테스트 52개 중 49개 통과, 3개 건너뜀. 이 중 SuperBPE 상속 시험은 고정 fork에서 별도 실행해 통과했다. 나머지 2개는 CUDA 전용이며 이번 감사는 실행 중인 GPU 학습을 보존했다. 현 시점의 핵심 미해결 사항은 멀티모달 문항 제외·검수와 언어 평가 입력 무결성이다.

### 재현 명령

저장소 루트에서 고정된 로컬 캐시를 사용한다. 아래 명령은 집계만 표준출력에 내보낸다.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv-tools/vlm-python/bin/python -m scripts.audit_protocol_inputs
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv-tools/vlm-python/bin/python -m unittest discover -s tests -v
TEST_SUPERBPE_FORK=1 .venv-tools/superbpe-python/bin/python -m unittest discover -s tests -p test_superbpe_inheritance.py -v
```

점검 중 170M 정기 VAL이 종료됐다. 16:49 KST, 500K targets의 task CE 4.727549, auxiliary loss 0.00172537을 확인했고 연구계획서 §3.6.4의 실측 셀과 [누적 CSV](language-validation-200m.csv)에 반영했다.
