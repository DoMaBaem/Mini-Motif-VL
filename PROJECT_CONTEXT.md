# Mini-Motif-VL — 연구 및 구현 인수인계

2026-12-01 기준 Ubuntu 26.04.1에서 Vision 13개 본학습, 공통 LM 200M, Alignment 3종과 선정된 C4의 Joint·Instruction SFT를 완료했다. 공통 LM의 200M VAL CE는 4.702845, C4 CP-4의 내부 VAL CE는 3.603278이다. CP-5 원천 문답 2,000개와 유효 target 수를 검증했다. [LM 결과](results/language-milestones-180-200m.json) · [CP-4 결과](results/vlm-20261128/sft-c4.json) · [CP-5 데이터 감사](results/cp5-source.json)
11월 29일 중간 기록에서 CP-1의 170M VAL CE는 4.727549였고 Vision의 Alignment 후보는 C4·G*·B0였다. [당시 손실 곡선](results/language-loss-through-170m/loss.png)

상세 명세는 [최종 연구계획서](https://docs.google.com/document/d/1Pz29BPBFuvi40DFzrqL5UWG7N59czNQ2zUftlitu32E/edit)에 있다. Work/Codex 시작 시 이 파일과 AGENTS.md, EXPERIMENT_STATUS.md 및 계획서 PDF(수식·그림 포함)를 함께 확인. 접근 불가 시 사용자에게 PDF 요청. 본 문서와 원문 충돌 시 기록하고 사용자에게 확인.

## 목적 및 범위
- Motif-3의 설계를 소형 VLM에 적용하고 Vision Encoder의 Attention, FFN, Residual 및 attention 범위가 성능·토큰 효율·표현·비용에 미치는 영향 분석.
- Student 전 가중치 From Scratch. 기존 Motif 가중치 사용 금지. 최종 모델에서는 같은 원천 문답과 학습량에서 전체 미세조정(Full SFT)과 LoRA SFT의 성능 및 비용을 비교한다.
- 연구 질문 중심의 통제 실험; 단순 분류는 Vision 후보 탐색용이고 최종 산출물은 이미지→자연어 VLM.
- 기말 과제: 시각지능학습, 제출 2026-12-09 23:55 KST. 5분 발표 영상(결과 데모 포함), 발표자료(데이터 경로 및 HF system card/GitHub 링크), 소스코드 압축파일. 평가: 타당성/창의성 20, 데이터 20, 기술 이론·구현 30, 결과/활용 20, 오류·해결 10.
- 내부 실험 완료 목표 12-01, 예비일 12-02. RTX 5070 Laptop GPU 실측 환산과 단계별 예산 합계 69–72 GPU시간(5–8 Vision, 40 Decoder, 16 멀티모달 학습, 8 평가·분석), 구현·데이터 준비 별도. 예산 초과 자동 축소 규칙 없음. Seed 42 단일 실행, 통계적 유의성 주장 금지.
- 모델 전체 약 150–220M 잠정 범위(약 0.19B 추정); 구현 후 실제 total/trainable/active params 구분. 규모 확대 금지.

## 아키텍처
| 모듈 | 확정 설정 |
|---|---|
| Vision | 224×224, patch 16, 196 tokens, D384, 8 layers, 6 output heads×64, pre-RMSNorm, QK-Norm, 2D RoPE, absolute PE 없음 |
| Vision Hybrid | W-W-W-G-W-W-W-G; W=7×7 2D spatial window, 양방향; 1D sliding으로 대체 금지 |
| Vision FFN | GELU hidden1536 / SwiGLU 및 Gated PolyNorm hidden1024; 층별 PolyNorm 계수 |
| Vision Differential V2 | signal Q6 + noise Q6, K6/V6, 각 쌍 동일 K/V, head_dim64, 출력 384, λ=sigmoid(XWλ), Wλ=0; GDA/latent 압축 없음; 추가 Q·λ 비용 보고 |
| Vision residual | Addition / mHC / Modified mHC, 4 streams, Sinkhorn20; 동일 random-init mapping; mHC post multiplier 2, Modified 2→1 선형(전체 Vision optimizer steps) |
| Vision pretrain | mean pooling + 100-class linear head, classification CE; 이후 head 제거 |
| Connector | 2×2 spatial merge concat 1536→768→768 MLP GELU; 196→49 visual tokens |
| Decoder | D768, 12 layers (1 dense + 11 MoE), GDLA, Gated PolyNorm, Modified mHC |
| GDLA | signal12/noise3/KV3, Q/KV latent128/128, QK dim64(content32+RoPE32), V dim64, causal G-W-W-W 패턴, window128, decoupled 1D RoPE, 연속 visual-text positions |
| MoE | 8 routed experts, top2 + shared expert1, expert hidden512, expert별 PolyNorm; dense hidden2048 |
| Decoder mHC | 4 streams, Sinkhorn20, post multiplier1 고정(공개 예제) |
| Text | context512(visual/prompt/special/answer 포함), SuperBPE vocab32768, tied embedding/LM head |
| 제외 | Vision output gate, DeepStack, MTP; Decoder MTP 없음; GRPO 제외 |

FlashAttention 지원 경로 우선, SDPA fallback 및 실제 backend 기록. Attention map 추출과 속도 측정 forward 분리. 원본 구현 기준 commit f2cad4115bde073bc61dead4dce8db9711db0ab6: https://github.com/MotifTechnologies/motif3-training-example/tree/f2cad4115bde073bc61dead4dce8db9711db0ab6

## 초기화
공식 코드 역할별 초기화 기준. 평균0, trunc normal ±3σ. embedding/tied head 한 번만 σ=.02; Decoder Q/KV 입력·확장 및 output gate σ=.02; attention output, FFN W2/W3 σ_l=.02/sqrt(2(l+1)), l=0부터(depth_init=True); W1 gate σ=.02; router는 공개 구현의 `router.init_weights(σ_l)`와 동일한 난수 초기화를 사용한다. Vision Q/K/V·FFN 역할별 동일 정책 적용. Differential/GDLA Wλ=0. PolyNorm raw 1/3, bias0, sigmoid 후 약 .5826, output scale .5(공식 코드 확인). mHC random-init: merged projection Xavier uniform, αpre/post/res Normal(0,.1), pre/post bias0, res bias Normal(0,.1); 동일 mapping 재사용. Norm scale1, linear bias0. Patch embedding/Connector Xavier uniform gain1, 분류 head trunc normal .02. 공통 초기값 재사용, 추가 모듈 RNG 분리.

## 학습 공통 설정
AdamW peak1e-4/min1e-6, β(.9,.95), eps1e-8, wd.05(bias/norm/scalar·vector 제어 제외), warmup5% + cosine, clip global norm1, BF16 + FP32 optimizer state 및 민감 norm/router/control 연산, gradient checkpointing, dropout0. Vision micro16×acc1; LM/VLM micro1×acc16; effective batch16. Seed42. VAL 매 5% 진행률; raw loss와 smoothing 구분. CP-5 Full SFT와 LoRA SFT는 peak1e-5/min1e-6. Alignment/Joint/SFT 각 1 epoch(20K/10K/10K, 1,250/625/625 step). Alignment 후보는 같은 데이터 순서와 LR을 사용한다. 추가 학습은 VAL 검토 후 별도 제안한다. Decoder 층 번호는 1부터 세며 1층 Dense, 2층 aux 2.4e-4, 3–5층 2e-4, 6–12층 1e-4, bias 갱신률 1e-3이다. CE는 유효 target 평균, sequence-wise aux는 층별 가중합 후 microbatch 평균. 층별 expert 할당률, gate·할당 entropy, 최대/평균 부하와 CV를 기록한다.

## 데이터 및 Tokenizer
- ImageNet100: https://huggingface.co/datasets/clane9/imagenet-100 ; 원 Train에서 클래스당 300 train/50 val, 원 validation 5000을 최종 Test. 총 30k/5k/5k, 10 epochs. 원본 짧은 변160px 축소본. Train RandomResizedCrop224+flip, eval resize+center crop, ImageNet norm. 멀티모달은 비율 유지 resize/padding, flip/crop 제외.
- Language: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 (kor_Hang) + https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu . Train 200M target tokens (140M KO/60M EN), VAL 및 Test 각 .5M (350K/150K). 문서/중복 그룹 분리 후 tokenize/pack, VAL/Test는 tokenizer 학습 제외.
- SuperBPE32K: https://github.com/PythonNut/superbpe ; vocab32768(8 special BOS EOS PAD UNK IMAGE USER ASSISTANT SYSTEM 포함), transition24576, 원문200MiB UTF-8 bytes KO70/EN30, NFC, no lowercase, 256 byte coverage, 공백/개행/숫자 보존. 비교 BPE32K, SuperBPE32K, SuperBPE64K(transition49152), 원 Motif tokenizer(공개 vocab220160); 같은 heldout KO/EN 각1000문서. BPT, TPC, token saving vs BPE32K, roundtrip 복원률; raw CE/Tokens@Loss cross-tokenizer 비교 금지. LM은 SuperBPE32K 하나만 훈련.
- Caption: https://huggingface.co/datasets/kms7530/ko-coco-bal (captions_ko/en 목록, GPT 통합 caption_ko 제외). 한국어 QA: https://huggingface.co/datasets/etri-vilab/Ko-LLaVA-Instruct-150K (COCO train2017 이미지 연결, 독립 first human/gpt pair). 영어 QA/OCR: https://huggingface.co/datasets/HuggingFaceM4/the_cauldron (vqav2/textvqa/docvqa).
- Alignment 20K: KO14K/EN6K captions. 고정 지시문은 한국어 “이미지를 설명해 주세요.”, 영어 “Describe the image.”이며 세 후보가 같은 목록과 순서를 사용한다. Joint 10K: caption4K(KO2800/EN1200), VQA4K(KO2000/EN2000), OCR/doc2K(각1000). Instruction10K: KO QA7000, 영어 vqav2/textvqa/docvqa 각1000. 표본=1 image+1 caption 또는 독립 QA. 단계 간 train 이미지 재사용 허용. 영어 OCR 학습 한계 명시.
- 공통 VAL/Test 각1000: KO caption350, EN caption150, KO VQA150, EN VQA150, TextVQA100, DocVQA100. Alignment VAL은 caption500만. 전체 단계 글로벌 이미지 그룹 split, COCO ID+decoded hash, 원천 간 중복 및 외부 benchmark 이미지·문항 대조. 실제 접근/라이선스/필드/표본 수 확인 후 manifest 고정. 무단 대체 금지.
- 선택 확장 CP-6은 국어·수학·영어 평가원 기출 문항 이미지를 사용한다. 기존 농산물 주문 후보는 품목명·단위 검수 부담 때문에 보류했다. 2022~2024학년도 Train 1,170문항, 2025학년도 Val 390문항, 2026학년도 Test 390문항. C4 CP-5 Full SFT에서 새 LoRA를 학습하고 과목별로 평가한다. [설계·실행 안내](docs/csat-domain-adaptation.md)

## 실험 순서
1. 데이터/Tokenizer/Pilot; Vision 및 LM 독립 실행 가능.
2. Vision 개별 후보 (모두 Hybrid):
| ID | Attention | FFN | Residual |
|---|---|---|---|
| B0 | MHA | SwiGLU | Addition |
| A1 | Differential V2 | SwiGLU | Addition |
| F1 | MHA | GELU | Addition |
| F2 | MHA | Gated PolyNorm | Addition |
| R1 | MHA | SwiGLU | mHC |
| R2 | MHA | SwiGLU | Modified mHC |
3. C1=A*+F*, C2=A*+R*, C3=F*+R*, C4=all; 각 축 VAL 선정 대안, 중복 생략. G0=B0 Global, G*=선정 후보 Global. 내부 최대12개. DeiT-S/16 비증류 pretrained=False, 12 layers/D384/6heads/patch16, 100classes, 동일 10 epochs/data/optimizer/augmentation. 규모 차이 보고.
4. 선정: 동일 최종 학습량 VAL CE 최저의 상대1% 이내 후보군 → 사전 고정 Tokens@Loss → VAL task score → 총 학습시간 → peak allocated VRAM. Rank/Entropy/Outlier는 진단만. Pilot에서 목표 L1*,L2* 확정 후 본 실험. Test는 선정 후.
5. 공통 LM NTP 200M, checkpoints 10/20/50/75/100/150/200M, CP-1 Language=200M. 전체 24,480 step의 첫 1,224 step(5%) 선형 warmup 후 cosine decay. VAL 매 10M, 총 20회. 합성 GPU 처리량 환산 35.23시간, 잠정 예산 40시간. Vision CP-1 별도.
6. 상위 Vision2 + B0(중복 제외) 동일 CP-1 LM, 동일 connector init, Vision/Decoder frozen, Connector만 학습; caption20K/VAL500 CE로 최종 하나 선정(CP-2). Frozen decoder를 통한 입력 gradient 유지.
7. 최종 하나 Joint10K 전체 업데이트(CP-3), Instruction SFT10K 전체 업데이트(CP-4). 응답 토큰만 CE, prompt/pad/visual mask.
8. 같은 C4 CP-4에서 Full SFT와 LoRA SFT로 분기한다. 기존 Train에서 관측한 이미지 그룹 중 해당 이미지의 Joint·SFT에 쓰지 않은 질문을 뽑고 외부 금지 질문 및 평가 이미지 그룹을 제외했다. 두 분기 모두 `cp5-source.jsonl`의 원천 답변과 EOS를 학습한다. 한국어 VQA 1,400개, 영어 VQA·TextVQA·DocVQA 각 200개, 2,000개 고유 이미지 그룹이다. Seed 42의 질문 순서와 누적 target 수, LR 스케줄, 공통 VAL을 고정해 1 epoch에 각각 106,463 targets와 125회 업데이트를 사용한다. [감사 결과](results/cp5-source.json)

   - Full SFT는 Student 전체 179,585,128개 파라미터를 갱신한다.
   - 승인된 LoRA 설정은 rank 8, alpha 16, dropout 0이다. 12개 GDLA 블록의 `q_down`, `q_up`, `kv_down`, `kv_up`, `out`에 적용하면 학습 파라미터는 466,944개다. 원래 파라미터와 expert routing bias를 동결하고 CE·auxiliary·expert 지표를 기록한다. [설정 파일](configs/multimodal/stages.json)
   - 공통 VAL 1,000개에서 CP-3·4·5-Full·5-LoRA의 최종 응답 CE를 비교해 데모 체크포인트를 선정한다.

9. 최종 평가/분석/데모. 모든 Test 최종 선택 후 1회; 결과를 보고 구조 재선정 금지.

## 평가/분석
- ImageNet100 Test5000: B0/최종/DeiT-S Top1 및 비용. 내부 LM Test .5M, VLM Test1000 CE; 유효 target 합계로 평균, 언어/과제별 로그.
- KoBEST 공식 Test 5 task(BoolQ/COPA/WiC/HellaSwag/SentiNeg) Macro-F1, Accuracy, HellaSwag acc_norm. KMMLU 45분야×40=1800, 분야 macro accuracy. 공통 CP-1 0-shot, 공식 prompt·구분 공백을 보존하고 질문과 후보를 독립 인코딩해 후보 토큰의 log-likelihood를 계산한다. 길이 초과 실패 sentinel -1, 기존 labels만 macro-F1, 실패는 FN.
- TextVQA 공식 VAL1000(VQA consensus), DocVQA VAL1000(ANLS), K-MMBench 공개 dev4329 rows(회전 포함, CircularEval 원 질문 모든 회전 정답). CP-3/4/5-Full/5-LoRA 및 SmolVLM-256M-Instruct(native processor; 사전학습/해상도 차이 명시). 0-shot, greedy, max_new_tokens64(VQA/doc), 8(K-MMBench), 공개 한국어 template/static extraction. 문맥512 초과 임의 절단/제외 금지, 0점 및 실패율 기록. 평가 목록 Seed42 고정; 데이터셋 실제 revision/공식 채점 확인.
- Loss/efficiency: raw Train/VAL CE, Tokens@Loss=연속 두 VAL checkpoint에서 목표 이하인 첫 시점(보간/외삽 없음), 미도달/N/A 명시. 누적 patch/merged/text/target tokens 분리. Rank: stable rank ||W||F²/||W||2², spectral entropy p_i=σ_i²/Σσ², exp(H), normalized 기준; zero energy N/A. 동일 VAL256 이미지, 비중심화 hidden, padding/special 제외. GELU gate 비교 없음.
- Attention entropy: 허용 keys log-normalization; MHA 및 signal/noise 각각, signed D 직접 Shannon 금지, abs-normalized proxy 보조. Landscape B0/R1/R2 filter-normalized 21×21 ±.1; RMS outlier τ6, F2 포함. 대표 checkpoints 0/10/25/50/75/100%. GPU params/FLOPs/VRAM/latency/throughput, warmup20+100 repeats median/p95, actual backend/dtype; optional kernel/roofline supported counters only. 수식 정확한 정의는 PDF 2.6 참조.
- 결과표/그래프는 계획서 3장과 일치, 실측 전 —. 외부 모델과 raw CE 비교 금지, architecture 효과는 내부 통제 비교 중심. 1 seed 한계와 저학습량/정렬 proxy 한계 명시.

## 후속 연구

MOPD(Multi-teacher On-policy Distillation)는 후속 연구로 남긴다.

## 주요 자료
- Motif-3: https://arxiv.org/abs/2608.09119
- Differential V2: https://huggingface.co/blog/microsoft/diff-attn-v2
- DeiT: https://github.com/facebookresearch/deit
- SmolVLM: https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct
- KoBEST: https://huggingface.co/datasets/skt/kobest_v1
- KMMLU: https://huggingface.co/datasets/HAERAE-HUB/KMMLU
- K-MMBench: https://huggingface.co/datasets/NCSOFT/K-MMBench
- evaluators: https://github.com/EleutherAI/lm-evaluation-harness ; https://github.com/EvolvingLMMs-Lab/lmms-eval
