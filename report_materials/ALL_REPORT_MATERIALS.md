# DATA304 Final Project Research Materials

Local Recall@10 and the available Kaggle Public scores are reported side by side. The handoff contains no review text or original case identifiers.

## Contents

- [00_EXECUTIVE_SUMMARY](00_EXECUTIVE_SUMMARY.md)
- [01_REQUIREMENTS_CHECKLIST](01_REQUIREMENTS_CHECKLIST.md)
- [02_DATASET_AND_PROBLEM](02_DATASET_AND_PROBLEM.md)
- [03_FINAL_METHODOLOGY](03_FINAL_METHODOLOGY.md)
- [04_TRAINING_PROCESS](04_TRAINING_PROCESS.md)
- [05_EXPERIMENT_HISTORY](05_EXPERIMENT_HISTORY.md)
- [06_BASELINE_COMPARISON](06_BASELINE_COMPARISON.md)
- [07_ABLATION_STUDY](07_ABLATION_STUDY.md)
- [08_ERROR_ANALYSIS](08_ERROR_ANALYSIS.md)
- [09_CASE_STUDY_GUIDE](09_CASE_STUDY_GUIDE.md)
- [10_FAILED_EXPERIMENTS](10_FAILED_EXPERIMENTS.md)
- [11_MATHEMATICAL_FORMULATION](11_MATHEMATICAL_FORMULATION.md)
- [12_REPRODUCIBILITY](12_REPRODUCIBILITY.md)
- [13_COMPLIANCE_AUDIT](13_COMPLIANCE_AUDIT.md)
- [14_RESEARCH_CONTRIBUTIONS](14_RESEARCH_CONTRIBUTIONS.md)
- [15_REFERENCES](15_REFERENCES.bib)
- [16_RECOMMENDED_PAPER_OUTLINE](16_RECOMMENDED_PAPER_OUTLINE.md)
- [17_EVIDENCE_INDEX](17_EVIDENCE_INDEX.md)

---

# 연구자료 요약

- **최고 기록과 파일** — v649_leaf384_mean, 로컬 Main **0.86800**, Alt **0.86050**, 사용자 보고 Kaggle Public **0.85970**. 이전 v649 Public **0.85748** 대비 +0.00222 (+0.222 percentage points). 공개 점수 기록은 보존된 CSV SHA와 연결된다. 실제 Private 선택·점수는 미확인.
- **주요 로컬 최고** — 동일한 4,000개 두 경로에서 v788_disputed_seats **0.87500 / 0.86550**. Public **0.85678**. 후보 가용성 편향과 반복 검증 사용이 있어 단순 모델 선택 근거로 제한한다.
- **최신 실험** — C161 mean scale refit은 mean 대비 Main −3건, Alt 0건. 추가 CSV 없음.
- **실제 최종 방법** — Reference-aware hybrid candidate generation, listwise fusion, 10-round cross-query competition 및 참조 위치 보존을 갖춘 v649에 384-token E5-large v1과 gold/expanded head의 평균 logit difference를 붙였다.
- **최종 오답의 주 후보 내부 비율** — Main 449/528 (85.0%), Alt 471/558 (84.4%). 후보보다 최종 후보 내 판별이 큰 병목이다.
- **필수 baseline 통지** — BM25/Dense/Fine-tuned LTR의 로컬은 0.18750/0.02275/0.40150. 각 Kaggle Public 점수는 기록 N/A. 세 생성 CSV는 있다.
- **조사 범위** — 원장 6,125행(3,425 실험 ID, 127 partition), 통합 3,468행, Python AST 1,815개, Git 커밋 1,918개, 파일 13,663개, 숫자 JSON 2,177개, 외부 로컬 cache 2,808개 목록. 버전 1~810 및 이후 주요 연구를 계보로 추적했다. 모든 binary나 모든 코드의 실험 단위 동작을 재실행한 것은 아니다.

정리 저장소에서 공식 CSV 결정 재생을 전 19,858행에 대해 검증했다. 전체 원데이터 학습 재현, beam 밖 ground-truth, 미확인 외부 API ledger에 대한 주장은 하지 않는다. 증거는 17_EVIDENCE_INDEX.md를 참조한다.

---

# 교수님 요구사항 점검

final_project.pdf 7쪽을 직접 확인했다. 영문 ACM Small 공식 템플릿 PDF 최대 8페이지, Kaggle Private 50%, 보고서 50%, GitHub 커밋 10개 이상 +2%다.

| 요구 | 상태 | 근거 |
|---|---|---|
| 전체 방법·설계 근거·훈련·예측 Figure | 자료집 준비 | Figure 1, 본문 03·04·11 |
| BM25, Dense Retrieval, Fine-tuning with Learning-to-Rank | 구현·로컬·예측 확인 | 06 및 Table 1 |
| 세 baseline의 Kaggle Recall@10 | **세 개 Public 증빙 N/A** | 교재 p.6, README, predict metrics |
| 성공 1·실패 1, 리뷰 단서 | 로컬 검증 사례 확보 | 09, case_coverage.csv, private case keys |
| 구체적인 재현 README 및 다단계 .sh | 정리 저장소에 반영 | run.sh, README, 12 |
| 외부 평가자의 최고점 완전 재현 | 점수→CSV 검증, 원데이터 재훈련 및 자산 다운로드 URL 미확인 | 12 |
| 레포 지정 이름·공식 CSV 이름 | 확인 | 20262R0136DATA30400, 2024320335_final.csv |
| Kaggle 팀 지정 User ID·Private 선택, LMS 제출 | 미확인 | 인증 대상 |
| ACM English 8-page final paper | 본 작업은 자료집 | 사용자 작성 대상 |

안내문 p.7에서 여러 단계라면 전체 실행 .sh 및 대용량 중간 파일/모델 경로를 요구한다. 표에는 Local 옆에 Public을 두고, 미확인 Public 및 Private을 로컬로 대체하지 않는다. [ACM Small Standard Format](https://www.overleaf.com/latex/templates/association-for-computing-machinery-acm-small-standard-format-template/sksvmbxyfhnw).

---

# 문제 정의와 데이터

카탈로그 \(\mathcal D=\{d_i\}_{i=1}^{50,000}\), 쿼리 \(q=(r_1,\ldots,r_5)\), 유일한 정답 \(y_q\). 예측은 서로 다른 상품 ID 10개인 \(S_{10}(q)\). \(\operatorname{R@10} = \frac1N\sum_q{\bf1}[y_q\in S_{10}(q)]\). 1위와 10위가 동등하다. 후보 Recall@K는 해당 후보 목록에서 정답이 존재하는지를 뜻한다.

| 파일 | 크기 | 실제 구조 |
|---|---:|---|
| catalog.json | 50,000 | 고유 item_id와 title, store, features, description |
| train_gold.json | 20,000 | query_id, gold item_id, category_path, reviews |
| test_queries.json | 19,858 | query_id, reviews. 숨은 item_id/not observed |
| category_taxonomy.txt | 500 | category paths |

20,000 gold 상품은 각각 한 훈련 query만 가진다. 정확히 5개 후기씩 train 100,000 / test 99,290개. 다섯 필드는 text, rating, verified_purchase, helpful_vote, timestamp. 카탈로그 결측률 title 0%, store 0.056%(28), features 2.458%(1,229), description 39.674%(19,837). 텍스트 공백 단어 중앙값 19/1/115/29, 95백분위 32/3/287/255. 후기 길이 중앙값 train 49/test 51, p95 225/240. 인증 비율 89.08%/88.97%, timestamp null 0/0. 정규화 제목 완전 일치 중복 0이지만 상품 변종·근사 중복 부재를 뜻하지 않는다.

카탈로그 40%는 제공 gold 레퍼런스에 해당한다. 두 로컬 경로에서는 각 2,000개 reference available. Test의 숨은 정답과 제공 참조의 정확한 중복률은 미확인. 500개 학습 카테고리의 라벨 수 중앙값 20, 최대 190, 75백분위 35다. 원본 카탈로그에 category_path가 없다. 전체 카테고리 당 20개라는 해석을 적용하지 않았다.

English — *Five reviews jointly describe one target catalog item. The evaluation rewards finding the correct item anywhere in the ten-item output.* 집계는 tables/dataset_stats.json.

---

# 최고 기록의 실제 아키텍처

**v649_leaf384_mean**은 보존한 공식 v649 top10과 300 후보의 post-market 점수를 fixed prior로 사용한다. 최종 E5 branch는 후보 범위를 변경하지 않는다. 상속 경로와 신규 계산을 구분한다.

| Phase | Input → Output | 구현·설계·근거 |
|---|---|---|
| Preprocessing | catalog metadata 및 후기 5개 → 채널별 token/view | main.words/catalog_texts의 제목 중복, store/features/description, 채널별 vocabulary. 최종 E5는 개별 후기 `query:` prefix와 96-window (최대 92 payload) masked pool/centering/L2, 상품은 `passage:` 최대 384. 결측은 존재하는 필드로 표현. |
| Candidate generation | multiple channels → 300 distinct | choice_fusion.merge의 catalog 196, ref NN 32, ref tree 32, wide 40. 이 순서로 우선권, 최초 등장 중복 제거; 남은 catalog 후보로 보충. 숫자는 지명 수이며 exclusive 출처별 실제 수는 달라진다. Main/Alt Oracle .97125/.96925. |
| Candidate-level scoring | raw/censored retrieval arrays → fused score | choice_fusion.design의 25차원 기저와 L2 listwise CE. official_401_panels 및 official_649_market 계열 reference/cold 판정, 채널 가용성, cross-encoder, 리뷰 메타데이터 등 별도 패널 가용. |
| Market competition | raw p/s → post-market score | outside_pressure.clear 10회. 타 쿼리의 soft demand로 penalty. 같은 상품을 여러 query가 예측하지 못하게 하는 hard matching은 아니다. 신규 mean은 이미 저장된 post score를 사용한다. |
| v649 refinement | candidate ranks 및 별도 rescue 계열 → v649 top10 | official_649_market.combine, conserve_reference_set.restrict, official_649_origin, official_649_duel, cold_neighborhood, export_v649. Reference 보호 및 여러 cold selection. 다른 소스에서 주300 밖 hit까지 원본 list에 보존. |
| Mean final | old top10 및 300 p/post → 고정 reference와 새 cold slots | leaf384_v649.menus에서 cold incumbent부터 뽑고 최대 4개 challenger 추가 (width 14). 기존 순서의 score gaps를 유지하며 gold-only / pseudo-expanded E5 head 수정량을 평균. leaf384_v649.decide가 stable sort하여 같은 수의 cold 자리를 갱신, 나머지 보존. |

### 특징 정의와 사이즈

25기저 = reference indicator 1 + catalog/wide 각각 warm/cold 조건 2 × 4가지 + reference NN/tree 각각 4가지. 네 가지는 (1) `clip(x+5,-6,9)`, (2) observed score flag, (3) `max(0,x+2)`, (4) `max(0,-5-x)`. 존재하지 않는 채널의 값은 해당 채널의 최종 관측 score floor를 사용하고 reference channel은 cold에서 비활성. Fully assembled v649는 여러 단계·패널을 읽으므로 하나의 고정 feature count가 아니다. 다음 원본에는 panel/group 차원이 따로 있다.

| 계열 | 수학 및 계산 | 구현 / 관측 근거 |
|---|---|---|
| Sparse & semantic | BM25, cosine, lexical/dense ranks | main.py, candidate arrays. 채널 독립 Oracle은 해당 검증에서 모두 남아 있지는 않음. |
| Review-level | 개별 후기 scores, agreement and repeated evidence | final E5 buyer 5×1024. Gold/Pseudo end-to-end 비교는 paired section. |
| Reference | availability, NN/tree similarity, matching/overlap | choice_fusion, official_649_market. Warm/cold 관측 차이는 원인 분리 아님. |
| Metadata | rating/helpful/verified/time/length aggregation | official_649_calendar 및 역사적 metadata. 도입 단계 큰 변화, 단일 feature 효과 미측정. |
| Market | 타 query의 후보별 soft index pressure | outside_pressure.clear. +13/+17건 순증 pre↔post. |
| Final cold evidence | long E5 gold/pseudo logits 평균에서 common short logit 차감 | 두 residual head mean α≈.601848, TAU 16. Paired v649 대비 +0/+6. |

C157은 144에서 384 token으로 본 상품과 두 query head의 **score mean**을 쓴다. Probability mean, 별도 router, 시간 예측 penalty, full-volume C155는 별개 branch/실험이다. 노미네이션과 scorer의 품질이 향상된 방식은 05, exact formulas는 11을 본다.

---

# 실제 학습 및 검증

| 모델 | 입력 및 손실 | 파라미터 |
|---|---|---|
| BM25 | 상품 title×2, store, features, description. 결합 후기 word counts. 학습 없음 | k1 1.2, b .75, corpus vocab 40k |
| Dense | 상품 TF-IDF→SVD 96으로 EmbeddingBag 초기화, 동일 상품 두 token-drop views symmetric in-batch CE | SparseAdam .001, temp .07, epochs 2, batch128, dropout .20 |
| LTR | 동일 encoder 전체와 두 쪽 backprop. In-batch positives + 각 query top non-gold BM25 1개, unique candidates | Listwise CE, temp .07, epochs 3, batch128, dropout .10, SparseAdam .001 |
| Choice fusion | 25-trait candidate group, 정답 자연 포함 그룹에서 listwise CE | L2 계수 4, L-BFGS-B |
| C143 seller | E5-large v1 base 고정, query/value residual adapters, five review evidence | 144-token documents, 600 groups, AdamW, 해당 checkpoint local 약 402.6s |
| C148 seller | 같은 세부 카테고리 4~6 sibling positive docs, 각 query의 다섯 개 후기별 상품 CE | 384 tokens, 192 groups. 1,119 gold/156 earlier pseudo evidence, AdamW .000065, decay .01, AMP scaler 64, clip 1 |
| C149 heads | original E5 1,024→64→1,024 residual map, gold 9,599 / pseudo expanded 13,709 train examples | 4 epochs, AdamW .002, wd .02, leaf-hard negatives, frozen seller evidence |
| C155 | 장문 full-volume 별도 시도, atomic checkpoint 있음 | 중단. 최종 mean에서 사용 안 함 |

### Pseudo labels 및 leakage

C149는 제공 test query에서 joint encoding과 다섯 후기 개별 embedding 평균이 전체 50k 검색 첫 상품에 일치하고 두 margin 양수일 때 사용했다. 모든 20k gold item과 학습 리뷰 exact duplicate를 제외했다. 신규 predicted product당 하나의 최대 margin 쿼리로 제한하여 4,110개를 사용했다. 추정 leaf는 top-5 train catalog 이웃 다수결이며 배치에만 쓴다. 제공 test 데이터를 사용한 transductive self-training으로 명시한다. 이 4,110개와 C148 earlier pseudo source는 별개다.

### Split과 검증 왜곡

- Baselines seed 42: 16,000/4,000 product groups, catalog 50k. 검증 정답은 평가만 사용.
- v257 layout: 19,999 usable rows, 15,199 fit / 800 dev / 4,000 historical; historical 쿼리와 상품은 Main/Alternate 동일. 참조 조건 차이, warm 2,000/cold 2,000. 한 제공 행이 이 layout에서 빠진 정확한 원인은 미확인.
- C143/C148 Book 2 내부의 9,599 학습·내부 평가 960 제품 비교를 held 4,000의 v649 비교와 섞지 않는다. Main/Alternate는 쌍체 평가다.
- Local R@10 약 .5753 약한 학습 기준과 ~.80 strong dev 간 불일치. 그 환경에서 +197이 dev −1/+3으로 작아졌다. 과거 auxiliary retrieval에서 학습 상품 15,199개를 검색에서도 제외하면 후보/피처 가용성으로 split identity를 알려준다. 800/4000 route 규모, hard negatives 분포, 시점과 score scale도 일치하지 않았다.
- Strong OOF reconstruction은 기존 기준의 Top10/오답 후보 일치도 4.56·4.04 및 error type 10/29 대비 개선하려 했고 v649 원데이터 재훈련 완결을 확인하지 못했다. 독립 untouched 4,000이라는 주장은 금지한다.
- BM25/일부 전처리는 고정 heuristic으로 조기 종료 적용 없음. 각 후기와 문서 장문을 학습한 일부 고급 모델, 평가판에서의 seeds, local GPU, C148 시간이 기록되었다. 테스트 데이터 활용 범위는 Compliance와 함께 쓰고 데이터 전송을 추정하지 않는다.

근거 main.py, neural.py, choice_fusion.py, leaf384_train.py, leaf384_new.py, DEADLINE_RESEARCH.md, STRONG_OOF.md, V788_SHIFT.md·V795_EVIDENCE.md·V801_REPLAY.md.

---

# 개발 계보와 논문용 성과

Local은 표준 Main/Alt에 대응하는 값만 비교 표에 넣는다. 초기 단일-seed 성적이나 split이 불명확한 기록은 Other Validation Scores에 남긴다. version label과 실제 실험 ID가 달라지는 구간은 receipts에 연결했다.

| 시기 | 가설·실험 | 결과와 다음 결정 |
|---|---|---|
| v01–v20 | BM25, TF-IDF, LSA, individually encoded reviews, attribute lexical, pairwise·Plackett–Luce | Public v04 .71578, v16 .73350, v18 .73421, v20 .73411. 중요 근거 누락과 언어 표현 불일치. |
| v21–v30 | 다섯 후기의 rating/time/구매 상태 및 catalog 정보, 범주 선택, Top5 학습을 Top10 예측에 사용 | v21 .80259, 이전 공개 최고 대비 +.06838. v24 .82485, v30 .83160. 변경이 여러 개이므로 메타데이터 단일 인과 효과로 쓰지 않는다. |
| v31–v47 | 참조 phrase, attribute variants, lexical translation, reverse likelihood, oracle candidate unions | v33 .83170. 후보 밖 orthogonal 히트가 있어도 forced quota로 기존 정답을 잃었다. |
| v48–v241 | 차별적 의미 검색·pseudo signals, text distillation, residual, reference memory | v103 .83261, v197 .83432, v240 .83573, v241 .83593 기록. Qwen 실험은 별도 historical branch로 격리 후 종료. 이들 점수 중 대화 기록만 있는 경우 evidence status가 별도. |
| v250–v401 | 여러 자체 retriever 강화, broad/NN/tree union, choice fusion·cohort competition | v278 .83724, v307 .83815, v379 .84751, v401 .84933. 다중 채널 설계 근거와 candidate cutoff trade-off. |
| v402–v649 | protected warm, cold candidate lifts, side evidence via calendar/duel, sibling variants | v522 .85305, v571 .85396, v586 .85446, v649 .85748. v649 .86800/.85900 로컬. |
| v685–v810 | posterior score, disputed seats, cohort shifts, legal baseline and OOF diagnostics | v685 .87100/.85625 local, v788 .87500/.86550 local와 .85678 Public, v808 without density .86825/.85925 local. dev/test distribution mismatch 추적. |
| C143–C161 | long-document sibling contrastive adaptation, trained residual projections, filtered pseudo expansion, arithmetic mean | Mean .86800/.86050 local, .85970 Public. Scheduler/late fusion/C161 et al. no credible further gain. |

Table 2/5에 Local 및 확인된 Kaggle Public를 병기했다. Public 분모 미확인으로 Public 차이는 R@10/percentage points로만 표시한다. 차이 값이 논문에서 대비하는 버전을 명시하고 비교가 방금 이전 실험인지 이전 공개 최고인지 구별한다.

Early verified local landmarks: v04 stacked fusion .68275 and Candidate R@160 .95300; historical v21 .76375/.75650 and v24 .78975/.79475. Directly reported in README.md rather than the experiment IDs that appeared later. v24 specifically combines cold cutoff LambdaRank and age-adjusted helpful-vote evidence.

---

# 공식 비교 실험 세 가지

| Method | Local R@10 | Kaggle Public R@10 | Hits | Code |
|---|---:|---:|---:|---|
| BM25 lexical retrieval | 0.18750 | N/A | 750/4,000 | main.bm25_index, main.retrieve |
| Catalog-only contrastive dense bi-encoder | 0.02275 | N/A | 91/4,000 | main.fit_encoder, neural.BiEncoder |
| Supervised listwise fine-tuned dense bi-encoder | 0.40150 | N/A | 1,606/4,000 | main.fit_encoder, neural training and fine-tuning |

세 결과는 seed 42 / 제품 그룹 16,000 fit + 4,000 held / 50,000 검색이다. BM25 k1=1.2, b=.75, vocab 최대 40,000. Dense는 catalog TF-IDF 96d SVD로 EmbeddingBag을 초기화하고 단어 dropout 두 view로 대조 학습. LTR는 같은 embedding weight 전체를 label, in-batch positives, 각 query BM25 비정답 한 개의 listwise CE로 fine-tuning한다. 외부 pretrained Transformer 미세조정이라고 쓰지 않는다. 고정 Dense embedding 위에 다른 랭커만 학습한 실험과 구별한다.

근거는 outputs/validate_{bm25,dense,ltr}_metrics.json 및 validation CSV. 공식 테스트 예측은 outputs/<method>/predictions_<method>.csv. predict metrics의 Kaggle 항목 null과 당시 README의 미제출 기록 확인. 최저 비용 보완은 이 세 CSV를 2024320335_final.csv로 각 폴더에서 복사해 필요 시 참가자가 직접 제출하는 것이다. 원본 정상이라면 새 모델 학습이나 GPU가 필요 없다. 저장된 test 추론시간은 약 296/68/222초, 일부 cache 사용. 실제 독립 score receipt가 오면 N/A를 해당 Public R@10으로 교체한다.

---

# Ablation과 paired 비교

| Full / variant | Controlled unit | Main Local Δ | Alt Local Δ | 근거 및 한계 |
|---|---|---:|---:|---|
| Competition enabled / pre-competition | 같은 4,000, 같은 후보·raw scores, 10회 penalty 단계만 추가 | +.00325 (18/5, +13) | +.00425 (27/10, +17) | v679/v650 arrays와 stage_audit. 가장 해석하기 쉬운 stage ablation. |
| v649 Leaf384 mean / v649 prior | 같은 두 routes, frozen parent, protected references | +.00000 (14/14) | +.00150 (22/16) | C157. 두 bootstrap 구간 0 포함. 여러 학습 변경이 묶인 end-to-end comparison. |
| Mean / probability aggregation | frozen two heads and menu | +1 hit | −1 hit | 비교 방향 mean-minus-probability. Probability는 mean 대비 −1/+1. 선택 기준 불충족. |
| Mean / trimmed evidence | frozen base/shared evaluation | −2 hits | +7 hits | trimmed variant의 mean 대비 +2/−7. |
| Mean / bounded reliability reweight | 같은 메뉴, 기존 mean | 0 | 0 | 변경의 실제 이익 관측 안 됨. |
| v649 no external post-stage vs complete | 동일 cohort와 주 후보, 다음 stage의 **묶음** | +110 hits | +73 hits | post-competition에서 v649까지의 묶음. 신호 하나의 인과로 해석하지 않는다. |

BM25 Dense LTR는 same-split three-method benchmark이며 해당 최종 model에서 각각 한 구성요소만 제거한 비교가 아니다. Reference availability 그룹 비교도 causal ablation이 아니다. 동일 final score에서 No-reference retrieval, No-neural, No-tree, No-broad를 각각 제거한 paired artifact나 명확히 일치하는 공식 Public은 확인되지 않았다. 후보 수, cross-query iteration 대안, negative mining 조합은 원장에 개별 pilot이 있지만 분포나 채널이 바뀐 기록을 엄밀한 one-factor 결과로 쓰지 않는다. v808 without density는 비교 적용 여부와 전체 평가 경로가 v649와 같음을 별도 검증해야 한다.

Historical v21 controls on the early 4,000-query mixed split: text-only .71350, text with dates .75750 (+.04400, +176 net), all metadata .76375 (+.00625, +25 net). Source: README.md around L416. The settings were selected on these folds. New/lost decomposition for these exact component controls is not in this record.

---

# 실제 오답의 단계별 분해

| Stage | Main | Alt |
|---|---:|---:|
| Candidate Recall@300 | .97125 (3,885) | .96925 (3,877) |
| Before competition | .83725 (3,349) | .83650 (3,346) |
| After competition | .84050 (3,362) | .84075 (3,363) |
| Final v649 | .86800 (3,472) | .85900 (3,436) |
| Final mean | .86800 (3,472) | .86050 (3,442) |

각 분모 4,000. 별개의 후보 소스가 주 후보 밖에서 최종 hit 36/36을 유지했다. 따라서 주 후보 누락 115/123건을 최종 후보 실패로 전부 계산하면 안 된다. Final mean 오답 528/558 중 주 후보 안 449/471, 밖 79/87, 무참조 오답 348/362 중 안 300/299. Post rank 11–20에서 mean이 놓친 111/110, rank 21–50에서 149/160. 원 v649는 각각 106/108, 144/151.

- Competition → 전 단계 대비 Main 18 신규/5 손실, Alt 27/10. Final mean까지 220/110, 217/138. 원 v649 final까지 232/122, 228/155.
- v649 → Mean Main 14/14, Alt 22/16. Seed 304의 15,000회 paired bootstrap ΔR@10 95% 구간 [−.00275,.00250], [−.00150,.00450]. 반복적으로 본 같은 4,000 query이므로 이 구간은 모델 선택 편향을 교정하지 않는다.
- Mean warm/cold Main .910/.826, Alt .902/.819 (그룹 각 2,000). 참조 정보의 인과 효과와 해당 그룹 난이도 차이는 이 비교에서 분리하지 못했다.
- rank_cumulative.csv와 rank_bins.csv에서 R@1/5/10/20/50/100/200/300와 [1,2–5,6–10,11–20,21–50,51–100,101–300,outside]를 재현한다. 최종은 Top-10 전용이라 11 이후 precise rank N/A.
- Metadata 결측이 어떤 상품을 틀리게 했는지, 같은 leaf near-duplicate의 인과 기여는 비공개 test에서도 확인되지 않았다. 후보 조건이 비슷한 product variants를 case에서 반증할 수 있다. 예시가 대표성을 보장하지 않는다.

로컬 mean에서 .90까지 Main +128/Alt +158 필요. Oracle 여유에서 이 숫자를 그대로 실현 가능량으로 읽지 않는다.

### Diagnostic slices (catalog only)

Main with/without a nonempty description: .86888/.86682 (n=2,288/1,712). Median title-token Jaccard with the non-gold rank-1 item among misses already in the pool was .16667 on both routes; among misses outside the pool it was .08824/.06000. These are coarse overlap diagnostics, not purchase-level or variant-level causality. Category-size slices and metadata absence are available in metadata_slices.csv, category_training_size_slices.csv, and leading_rival_overlap.csv.

---

# 실제 로컬 사례와 사용 양식

tables/case_coverage.csv에 최대 세 개씩 14종, 각 Main/Alt의 실제 익명 케이스와 정답 순위를 기록했다. 안정적 성공, 어려운 성공, BM25 실패 후 최종 성공, Dense 적중·BM25 실패, 참조 가능 성공, competition 복구, refinement 복구, 신규 mean 성공, 무참조 실패, 후보 생성 실패, 재정렬 실패, refinement 손실, mean in/out 및 유사 후보용 검토 목록이 있다.

로컬 선택 예시는 `main-competition_recovery-1`(성공), `main-refinement_lost_hit-1`(실패), `main-hard_success-1`(대안)이다. 이름과 실제 순위는 CSV를 본다. 비교 Dense 성공/Reference available만으로 채널이 **그 사례를 인과적으로 복구했다**고 쓰지 않는다.

```powershell
python report_materials/analysis_scripts/stage_audit.py --local-cases cache/report_local_cases.csv
python report_materials/analysis_scripts/view_cases_local.py --list
python report_materials/analysis_scripts/view_cases_local.py main-competition_recovery-1
```

원래 캐시의 실제 query_id, 정답 상품 ID, 최종 10개 ID, 각 단계 점수와 rank는 로컬 별도 키 파일이다. Final miss rank 11, 주 후보 밖 rank 301은 sentinel이다. 사용자 본인이 로컬 터미널에서 `--show-reviews` 옵션으로만 상품·후기의 단서를 확인한다. 보기 내용을 외부 도구에 전달하지 않는다.

작성 양식 — case key / 각 단계 rank / 구매 대상을 드러내는 요소 / 실제 상위 오답과의 차이 / 왜 기존 점수로 반영되지 않았는지 / 불확실성. English phrase: *The target entered (or left) the top ten after [stage]; the locally verified evidence suggests [interpretation].* 관측과 사후 해석을 구분한다.

---

# 실패했지만 유용한 실험

| 방향 | 가설·방법 | 관측 | 연구적으로 남길 점 |
|---|---|---|---|
| v38–40 lexical translation / Local IDF / Reverse conditional likelihood | review–title bilingual-style statistic, label-free candidate-specific word salience, product→review likelihood | v38은 기존 후보 밖에서 31건 정답 발견. 기존 후보 슬롯을 30개 강제 대체하자 Oracle@300 .97250→.96425. 직접 rerank는 미채택. | 후보 최대화와 소실 비용을 함께 평가한다. 새 후보를 초과 합집합으로 계산하는 실험과 overwrite를 구분. |
| v788 Disputed-seat allocation | 경쟁 점수와 cold seat uncertainty로 선택 보정 | 로컬 .87500/.86550, Public .85678 vs v649 .85748 | historical local의 lead가 Public lead를 보장하지 않음. Augmented retrieval의 training-excluded availability 편향 발견. |
| Consumer channel | 소비자 표현에서 생성 단서 역추정 | 독립 weak .54975, 기존 대비 알려진 역사 평가 −2 hit | 약한 pipeline 단독 성공만으로 강력한 baseline에 대한 개선을 예측할 수 없다. |
| Hardware/competitions/gating | v685 probability, v808 no-density, early market swap | 로컬 일부 route만 개선. v685 .87100/.85625, v808 .86825/.85925 | 두 route와 provenance 일관성이 선택 조건. |
| 규격 모순/상품 판별 | 21–50위 cold 정답의 경쟁 점수 직접 교정 | 필요 score gap median 1.701/1.562, 유리한 변화 median .096/.083, 3개만 합쳐도 큰 실패층 해소 못 함 | 근본적으로 강한 오답 학습 분포가 필요했다. |
| Rough OOF adaptation | 약한 후보 경로에서 학습한 hard-negative discriminator | training-held +197, dev −1/+3, 기준 .5753 vs ~.80 | 강한 OOF 실제 오류 분포를 복원할 필요. 데이터 제외=검색 제외로 두어서는 안 됨. |
| C157 이후 변형 | probability mean, trim extremes, learned review weights, code/cross veto, scale refit | vs mean 순증 −1/+1, +2/−7, 0/0, +3/−4, −3/0 | 개선 양쪽 일관성 없음. 보고서에서 최종에 포함하지 않는다. |

1순위 인사이트는 후보 증가보다 확보된 정답의 cold 판별, 2순위는 동일한 split 및 availability 정책, 3순위는 순증과 손실 동시 검증, 4순위는 metadata와 참조가 제공하는 상호보완, 5순위는 선택 단계의 교체 리스크다. 측정된 현상에서 정확한 전역 causal 설명을 도출하지 않는다.

---

# 논문용 수식과 English pseudocode

### Task, sparse and dense scoring

\[
 \operatorname{R@10}=\tfrac1N\sum_{q=1}^N 1\{y_q\in S_{10}(q)\},
 \quad \operatorname{Oracle@K}(C)=\tfrac1N\sum_q1\{y_q\in C_K(q)\}.
\]
\(y_q\) is the unique target, \(S_{10}\) is the final slate, and \(C_K\) is the ranked candidate set before later additions. Code: main.py validation, stage_audit.py.

\[
 {\rm BM25}(q,d)=\sum_{t\in q} n_{qt}\log(1+\tfrac{M-n_t+0.5}{n_t+0.5})
 \tfrac{f_{td}(k_1+1)}{f_{td}+k_1(1-b+b\,|d|/\bar L)}.
\]
\(n_{qt}\) counts occurrences in the combined query, \(M\) documents, \(n_t\) frequency across documents. \(k_1=1.2,b=.75\). This code’s k1 saturation uses double title counts and a learned corpus vocabulary. main.bm25_index/retrieve.

\[
 v_{td}=(1+\log f_{td})\bigl(\log\tfrac{1+M}{1+n_t}+1\bigr)\quad(f_{td}>0), \
 \operatorname{cos}(h,d)=h^\top d/(\|h\|\|d\|).
\]
TF-IDF then L2 normalization for the sparse/SVD initialization. 96d trainable weighted embedding pooling then L2 for the early dense model; E5 mean mask then L2 for the final text branch. These encoders use the same cosine formula, different inputs and training.

### Objectives and competitive pressure

\[
 \mathcal L_{\rm dense}=\tfrac12[\mathrm{CE}(UV^\top/T,I)+\mathrm{CE}(VU^\top/T,I)],\quad T=.07.
\]
\(U,V\) are two word-drop document views of the same item ordered identically. \(I\) represents the diagonal target indices. LTR replaces document–document pairs with review positives \(y_q\), in-batch gold products and one BM25 non-gold per query.
\[
 \mathcal L_{\rm LTR}=-\sum_{q}\log\tfrac{\exp(s_{q,y_q}/T)}{\sum_{i\in C_B}\exp(s_{qi}/T)}.
\]
\(C_B\) is the deduplicated sampled product set. Choice fusion uses \(s_{qi}=\beta^\top x_{qi}\) and 4\(\|\beta\|_2^2\) regularization on the natural candidate slate. This is listwise softmax, not LambdaRank or pair logistic. main.fit_encoder, neural.py, choice_fusion.train.

\[
 a_{qi}=e^{\operatorname{clip}(w_0s_{qi}-w_1,-30,30)},\quad p_{qi}^{(0)}=0,\quad
 o_{qi}^{(t)}=\frac{a_{qi}}{1+\max(0,\sum_{j\ne i}a_{qj}e^{-p_{qj}^{(t)}})},\quad
 p_{qi}^{(t+1)}=\log(1+\max(0,\sum_{q'}o_{q'i}^{(t)}-o_{qi}^{(t)})).
\]
After 10 iterations \(s'_{qi}=w_0s_{qi}-w_1-p_{qi}^{(10)}\). Offer denominator is within-query competition excluding the candidate's own term; numerator is the unpriced \(a_{qi}\), as in outside_pressure.clear. Updates use a catalog bincount and the same pre-update prices for all queries. No convergence threshold. Final mean reads the frozen \(s'\).

### Long-document conditional adjustment

Let \(b_{qr}\) be the centered, normalized buyer vector for reviewer \(r\), and \(h_m\) the separately trained residual map for gold or expanded head. Let \(v_i^{384}\) and \(v_i^{144}\) be the corresponding product vectors. For \(\bar b_{qm}=\frac15\sum_r\operatorname{norm}(b_{qr}+h_m(b_{qr}))\),
\[
 \delta_{qi}=\alpha\,16\left[\tfrac12(\bar b_{qg}+\bar b_{qp})^\top v_i^{384}
             -(\tfrac15\sum_r b_{qr})^\top v_i^{144}\right],\qquad\alpha\simeq0.601848.
\]
Each review vector is normalized before pooling. The averaged buyer vector is not renormalized again in donor_contrast.measure, which computes the gathered dot product. References are leaf384_export.load_heads and leaf384_submission.predict. A menu is ordered by incumbent status then archived score. It has \(k_q\) covered incumbents and at most four challengers, with reassigned original sorted gaps \(P_{qi}\). Select the best \(k_q\) by \(P_{qi}+\delta_{qi}\), stable ties in menu order. Slots outside this menu are held fixed. leaf384_v649.menus/decide.

### Algorithm — Preserve reference slots while scoring cold candidates

~~~text
Input: five reviews, catalog, archived v649 candidate scores and slate
Compute channel nominations and the grouped candidate scores upstream
Re-use the archived 10-round competition-adjusted candidate scores
For each query:
    form a cold menu of scored incumbents and up to four challengers
    score the menu with the gold-only and pseudo-expanded projections
    average their long-document scores and subtract shared short evidence
    add the calibrated difference to the archived menu-score gaps
    select the best k menu items, stably breaking score ties
    replace the k eligible positions and preserve all other positions
Return ten distinct catalog IDs per query in the provided order
~~~

---

# 재현성 및 실행 환경

## 보관된 최고 제출 재현

- 공식 mean 제출 `submission/v649_leaf384_mean/2024320335_final.csv`. SHA-256 `b14ba994505f12e7b8a55530f53a43a5f668803057ea9f3fce0d4c7e0cb055f1`.
- 보존된 v649 원본 `releases/v649_protected_origin/submission_check.json`의 경로 및 별도 SHA. 기존 원본과 제출을 덮어쓰지 않는다.
- **결정 재생** — 정리한 저장소의 `predict_mean.py`는 제공 catalog/test JSON과 보관된 score/menu asset을 받는다. 입력 SHA 및 출력 SHA를 모두 검증한다. 로컬 asset은 `DATA304/cache/report_final_replay/official_mean.npz` SHA-256 `563bfc572ed4f486df67a3ca8b1531aeef2da52041927cc11ccf105093b29251`. 그 asset은 실제 두 E5 head 추론에서 얻은 점수로 만들었고 original 19,858×10 cache와 전 행 일치한다. 단순 CSV를 다시 저장하는 경로가 아니다.
- **원래 점수 생성** — 원본 폴더의 `leaf384_submission.py`가 오래된 official v649 arrays, E5 v1 벡터·adapter·buyer heads와 pinned tokenizer를 읽는다. 해당 원본을 보존한 환경에서 `python report_materials/analysis_scripts/export_local_replay.py --out cache/report_final_replay/official_mean.npz`. 이미 존재하면 다른 경로 사용. 여기에는 local RTX 3050과 독립 후기 token repair가 필요할 수 있다.
- **원데이터에서 전체 재학습** — historical v649 derived priors, frozen embeddings, repository 밖의 cache/checkpoint 및 전체 학습 입력 provenance가 필요하다. 깨끗한 clone만으로 원본 v649부터 최고점까지 새로 학습하는 재현은 아직 검증 불가다. 공식 배포 링크도 없다. Test row/product order를 암시하는 replay asset과 기존 캐시는 기록대로 로컬만 보존한다. 별도 자산 제공이 필요한 평가자에게 코드와 계보를 구분해서 안내해야 한다.

```bash
bash run.sh final --data /path/to/supplied/data --archive /path/to/local/official_mean.npz
python check_submission.py outputs/final/2024320335_final.csv --data /path/to/supplied/data
bash run.sh baselines --data /path/to/supplied/data
```

Windows PowerShell에서는 `python predict_mean.py --data ... --archive ...`. 저장소 경로에서 `python -B -m unittest test_predict_mean test_pipeline -q`. 단위 테스트는 모델을 재학습하지 않는다.

| 항목 | 기록 |
|---|---|
| Baseline environment | Windows, Python 3.13.11, NumPy 2.4.2, PyTorch 2.9.1+cpu. Pinned requirements.txt. |
| 원본 최종 점수 추론 | 로컬 NVIDIA GeForce RTX 3050 4GB Laptop. 16개 repair windows. GPU 384 seller adapter training은 `DEADLINE_RESEARCH.md` 기준 123.6초, peak allocated 약 1,991 MiB. |
| C143 | seller training 약 402.6초, peak allocated 1,598 MiB, 해당 GPU proof scope. |
| Colab | 과거 L4 시도 및 connector/session 종료 기록이 있지만 최신 mean의 필수 재현 단계가 아니다. |
| 난수 | Baseline seed 42, PyTorch 데이터 순서용 별도 epoch seed, NumPy/Python/torch seeds와 deterministic algorithms. 후속 GPU checkpoint마다 전체 seed와 난수 상태의 완전한 추적은 미확인. Bootstrap seed 304. |
| API | 이 재현은 API 및 업로드 없이 로컬에서 실행. 외부 checkpoint 사전학습은 Compliance 표 참조. |
| 최종 CSV | 19,858 row, ten distinct IDs per row, official query order, exact digest. |

원본 제출과 외부 모델 파일은 종전 경로에 보존한다. 자산 절대 경로 또는 Python 플랫폼이 다르면 원래 학습 경로에는 추가 설정이 필요하다. 최종 결정에 필요한 NumPy만의 replay와 실제 모델 재학습을 논문에서 동일한 주장으로 쓰지 않는다.

---

# Honor Code 및 모델 계보

| 점검 | 판정 | 실제 증거와 영향 |
|---|---|---|
| 제공 raw files, 정답 행 사용 | PASS (확인한 방법) | Baseline·C148/C149는 catalog/train_gold/test_queries 제공 데이터. Hidden label을 읽는 경로는 확인한 주요 코드에서 발견되지 않았다. 전체 역사까지 보증할 수는 없다. |
| Test unlabeled self-training | PASS (안내문 p.5의 제공 데이터 허용 범위) | C149는 제공 test 리뷰를 통해 만든 pseudo-label 4,110개만 사용. 실제 정답 아님. 보고서에 필수로 명시. 이전 exact duplicate filter와 gold item exclusion 확인. |
| E5 v1 | PASS (신규 구성의 식별 및 사용자 전달 Q&A 범위) / provenance 보강 필요 | `intfloat/e5-large` original v1 revision `4dc6d853a804b9c8886ede6dda8a073b7dc08a81`. E5 논문과 공식 레시피에 CCPairs 및 supervised mixture 문서가 있다. 거대 사전학습 corpus 전체 레코드의 독립 감사까지 완료된 것은 아니다. [E5 model card](https://huggingface.co/intfloat/e5-large), [Microsoft E5 recipe](https://github.com/microsoft/unilm/blob/master/e5/README.md). |
| E5 v2 | VIOLATION if used under the reported course clarification / final usage UNVERIFIED in all parents | 사용자 제공 교수 Q&A에서 `intfloat/e5-base-v2` 금지. 신규 mean delta 소스에서는 사용 확인되지 않음. 과거 이름·캐시가 있다고 해당 모델의 실제 사용을 단정하지 않음. |
| MiniLM cross-encoder lineage | RISK | `cross-encoder/ms-marco-MiniLM-L6-v2` 계열의 official MS MARCO 문서 존재. `v102`의 pinned base and weight checks와 v119/v121 연결 정황은 있지만 origin checkpoint가 train-input hash를 저장하지 않았다. mean은 v649의 frozen 이전 점수와 선택을 이어받는다. [Official model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). |
| MPNet | PASS (확인한 v649 선택 checkpoint 범위) / excluded model separate | `microsoft/mpnet-base` rev `6996ce1e91bd2a9c7d7f61daec37463394f73f09`, original MLM corpus 설명. `sentence-transformers/all-mpnet-base-v2`는 sampling config에 Amazon QA가 있어 제외. `mpnet_screening.md` 참조. [MPNet paper](https://arxiv.org/abs/2004.09297). |
| Qwen 기반 실험 | RISK (과거) | 별도 historical branch/LoRA 및 archived CSV 흔적을 확인. 현 신규 mean의 직접 구성과 정리 저장소에서 배제. 각 과거 실행의 외부 조건이나 확정 사용 범위는 개별 원장 확인이 필요. |
| Cross-query cohort | RISK | frozen v649에 여러 제공 query의 경쟁 점수 사용. mean export는 이를 새로 계산하지 않았지만 영향이 상속된다. 제공 test 데이터 사용 허용 문구만으로 cohort 처리의 구체적인 교수 판단을 추정하지 않는다. |
| 외부 서비스 / API | UNVERIFIED (전체 과거) | 코드 지원 API는 안내문상 GPT-4o mini, 최대 1,000회 및 모든 I/O 별도 제출. 이번 분석에서 리뷰 전송/유료 API 호출 없음. 전체 과거 호출·모델·I/O ledger와 리뷰 이전 경로 완전성은 검증 불가. |
| Test-hidden label / 외부 web data | UNVERIFIED (전체 과거) | 핵심 원본 steam에서 근거 없음. 논문·모델 카드 조사와 학습 데이터 사용은 다르다. |
| Git/ZIP 외부 전달 | PASS (이번 자료집 검토 범위) | 리뷰 원문·요약·재작성과 실제 사례 ID, 기록된 test 예측 파일, 로컬 replay 캐시 및 모델 binary는 handoff와 clean push에서 제외. |

`releases/v649_protected_origin/submission_check.json`, `mpnet_screening.md`, `leaf384_data.py`, `leaf384_new.py`, `DEADLINE_RESEARCH.md`의 provenance 문단을 사용했다. 외부 Colab의 실행·아카이브 기록과 외부 LLM API 호출 여부를 동일시하지 않는다. 위험이 해소되어야 한다면 과거 점수의 완전한 계보를 재확인하거나, 별도 적법한 공통 기준 생성이 필요하다. 후자의 성과를 원본 v649 성과로 대체할 수 없다.

The checkpoint-name census recorded nine exact names across 32 static/cache observations. See tables/checkpoint_name_inventory.csv. Research references to E5-small, ColBERT, SPLADE, Google BERT, and Qwen are tracked with explicit source locations. A mention or cache directory does not establish that a model was executed, allowed, used in a submission, or part of the final ancestry. The MPNet exclusion was separately checked against the pinned model card and training configuration.

---

# 논문용 핵심 기여 4개

1. **Reference-aware multichannel candidate generation.** 문제는 후기·카탈로그 표현의 차이와 레퍼런스가 없는 상품을 동일하게 점수화하면 후보가 좁아지는 것이다. Ref NN/tree와 catalog/broad를 합치고 censoring 값을 달리 했다. 300 후보 Oracle Main .97125/Alt .96925 및 85% 오답 내재가 근거. 채널 하나의 인과 효과는 별도 ablation 부재. *We construct a deduplicated union of catalog and reference retrieval channels and model the availability of channel-specific evidence.*
2. **Listwise fusion and iterative soft competition.** 같은 item에 여러 후기 bundle이 득점하는 경향을 soft penalty로 처리한다. 동일 후보와 score에서 +13/+17 순증, 동시에 5/10 손실을 관측했다. Cohort processing의 일반화·허용성 한계는 명시. *We discount items that receive strong competing support from other queries by iteratively adjusting a soft demand penalty.*
3. **Protected top-10 refinement with long-document buyer–seller contrast.** 기존 reference positions를 보존하되 unreferenced menu의 strong competitors를 gold-only 및 expanded head evidence로 재정렬한다. v649→mean +0/+6 local, 사용자 Public +.00222. 효과의 신뢰구간은 0을 포함. *A residual score from two independently trained query transformations reranks only eligible cold-product slots, preserving the original reference-supported decisions.*
4. **Paired stage-level failure audit.** Candidate presence, ranking, competition, refinement를 동일한 쿼리에서 분해했다. Mean miss 449/471이 후보 안에 있고 v788은 best matched local에도 Public 하락. Validation-data exposure와 reference distribution mismatch가 원인 후보. *We use paired error transitions to distinguish missed retrieval from lost ranking decisions and document where historical validation failed to predict the public result.*

기존 고전 알고리즘의 새로운 발명을 주장하지 않는다. 데이터 구조에 맞춘 시스템 설계와 평가를 기여로 정의한다.

---

## References (BibTeX)

```bibtex
@article{robertson2009bm25,
  author={Robertson, Stephen and Zaragoza, Hugo},
  title={The Probabilistic Relevance Framework: BM25 and Beyond},
  journal={Foundations and Trends in Information Retrieval},
  year={2009},
  doi={10.1561/1500000019},
  url={https://doi.org/10.1561/1500000019}
}
@inproceedings{karpukhin2020dpr,
  author={Karpukhin, Vladimir and Oguz, Barlas and Min, Sewon and Lewis, Patrick and Wu, Ledell and Edunov, Sergey and Chen, Danqi and Yih, Wen-tau},
  title={Dense Passage Retrieval for Open-Domain Question Answering},
  booktitle={EMNLP},
  year={2020},
  doi={10.18653/v1/2020.emnlp-main.550},
  url={https://aclanthology.org/2020.emnlp-main.550/}
}
@article{wang2022e5,
  author={Wang, Liang and Yang, Nan and Huang, Xiaolong and Jiao, Binxing and Yang, Linjun and Jiang, Daxin and Majumder, Rangan and Wei, Furu},
  title={Text Embeddings by Weakly-Supervised Contrastive Pre-training},
  journal={arXiv:2212.03533},
  year={2022},
  url={https://arxiv.org/abs/2212.03533}
}
@article{hu2021lora,
  author={Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  journal={arXiv:2106.09685},
  year={2021},
  url={https://arxiv.org/abs/2106.09685}
}
@inproceedings{ke2017lightgbm,
  author={Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
  title={LightGBM: A Highly Efficient Gradient Boosting Decision Tree},
  booktitle={Advances in Neural Information Processing Systems},
  year={2017},
  url={https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html}
}
@article{song2020mpnet,
  author={Song, Kaitao and Tan, Xu and Qin, Tao and Lu, Jianfeng and Liu, Tie-Yan},
  title={MPNet: Masked and Permuted Pre-training for Language Understanding},
  journal={arXiv:2004.09297},
  year={2020},
  url={https://arxiv.org/abs/2004.09297}
}
@misc{e5largecard, title={intfloat/e5-large Model Card}, author={Wang, Liang}, url={https://huggingface.co/intfloat/e5-large}}
@misc{minilmcard, title={cross-encoder/ms-marco-MiniLM-L6-v2 Model Card}, author={{Sentence Transformers}}, url={https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2}}
```

---

# ACM Small 8쪽 권장 구성

| Page budget | Section | 필수 주장 및 증거 | 축약 시 |
|---:|---|---|---|
| 0.30 | Abstract | 5-review, 50k product screening, hierarchical retrieval/ranking, best recorded .85970 Public 및 Local 병기 | 연구 동기와 한 줄 결과로 |
| 0.60 | Introduction | 어려운 상품 식별, 3–4개의 실험 근거 있는 기여 | 역사적 버전 번호 나열 생략 |
| 0.60 | Task & Data | Recall@10 식, 제공 데이터, 5 reviews, reference 유무 | 상세 결측은 한 행 |
| 2.15 | Proposed Method | Figure 1, 196/32/32/40 nominators, match features, listwise, 10회 competition, protected cold replacement와 E5 평균 | 초기 사용 모델 디테일은 Appendix/자료집 |
| 0.80 | Training & Validation | fixed groups, pseudo-label filter, MLP/adapter objective, same-product two views | 내부 Book 옵션 생략 |
| 1.40 | Experiments | Table 1 baselines, 주요 결과 4–6행, paired competition/mean, Local/Public 별 열 | 비용표 제외 가능 |
| 1.25 | Case Study & Discussion | 로컬 성공/실패 각 1, stage and warm/cold error decomposition, overfit/provenance caveats | 비슷한 사례는 한 쌍만 |
| 0.25 | Conclusion | 조건부 회복과 해소 못한 병목 | 짧게 |
| 0.65 | References | 원 논문 및 공개 모델 문서 | 버전별 기술 메모는 repo link |

Figure 1은 논문 필수. 다음 선택은 stage bar/line 또는 error decomposition 한 개다. 성공/실패 상세 내용은 사용자가 로컬에서 확인한 내용을 직접 작성한다. 실제 제출 코드와 영어 표현을 일치시키고, cohort 가정 및 self-training disclosure를 본문에서 생략하지 않는다.

---

# 근거 인덱스

| 주장 또는 산출물 | 원본 출처 | 범위 |
|---|---|---|
| 공식 요구, baseline Kaggle 세 개 | final_project.pdf pp.1–7 | 안내문 직접 확인 |
| 초기 Public | README.md 역사 부분, tables/public_history.csv, releases/*/public_result.json | inherited 기록, 온라인 Kaggle 계정과 독립 조회 없음 |
| 이전 v649 / mean Public | releases/v649_protected_origin/submission_check.json, releases/v649_leaf384_mean/public_result.json | 사용자 보고와 local asset SHA 연결 |
| 4k stage matrices | outputs/v679_replay/main.npz, alternate.npz; outputs/v650_mpnet/market649.npz | 후보 p 일치 검사, `stage_audit.py` |
| 고정 상품/참조 label | outputs/v257_local_index/layout.npz and witness.npz | 4천 unique pair 검증 |
| Mean local lists | E:/DATA304_local_cache/universe_choice/frontier/exchange/rotations/leaf384_completion/v649_comparison/reader_agreement.npz | C157 historical audit |
| 최종 추론 | leaf384_submission.py, leaf384_v649.py, leaf384_export.py, leaf384_choice.py, leaf384_v649_guard.py | 메뉴/두 head/CPU GPU 동작 |
| 상속 후보 경로 | DATA304_TECH_BRIEF.md, choice_fusion.py, official_401_panels.py, official_649_market.py, outside_pressure.py, official_649_calendar.py, official_649_origin.py, official_649_duel.py, export_v649.py | cache-backed lineage, 몇몇 prior의 원데이터 훈련은 미검증 |
| Baseline implementation | main.py, neural.py, check_submission.py, outputs/validate_*_metrics.json | end-to-end sparse embedding table update 확인 |
| 새 학습 | leaf384_train.py, leaf384_new.py, donor_reader.py, seller_reader.py, DEADLINE_RESEARCH.md C143–161 | hyperparameters 및 실험량 |
| OOF/eval 편향 | V788_SHIFT.md, V795_EVIDENCE.md, V801_REPLAY.md, V810_REPLAY.md, STRONG_OOF.md 계열 | group·후보 가용성과 검증 방향 |
| 공개 checkpoint | root pinned_* 및 releases/v649_protected_origin/mpnet_screening.md | 공식 문서와 파일별 PIN 확인 범위 |
| 조사 원장 CSV | experiment_master.csv, tables/score_ledger.csv | 행 범위, partition 단위; 같은 version 여러 실험/route 숫자는 별도 |
| 전체 자산 목록 | tables/artifact_inventory.csv, source_inventory.csv, git_timeline.csv, json_scalar_index.csv, coverage.json | 범위·방법 별도. Binary, raw text를 수작업으로 조사했다는 의미 없음 |
| 로컬 case archive | cache/report_local_cases.csv, stage_audit.py, view_cases_local.py | private local only. Git/ZIP 제외 |
| 벡터 그림과 표 | figures/, tables/, analysis_scripts/build_visuals.py | 증거 CSV에서 재생 |

조사 스냅샷 Git 원본 HEAD는 `4c2929e35a9f6787492cfdb776ce2e24fd9a5914`, 원격 main 기반 제출 worktree의 기점은 `57afbd1c80e9e3fc9fce5fab82d487defbad9386`. 원본 history를 정리라고 재작성하지 않았다. 최종 원격 HEAD와 검증 로그는 별도로 기록한다.

## Table 1. Official Baseline Comparison

| Method | Local R@10 | Kaggle Public R@10 | Hits/4000 |
| --- | --- | --- | --- |
| BM25 | 0.18750 | N/A | 750 |
| Catalog-only trainable Dense Retrieval | 0.02275 | N/A | 91 |
| End-to-end listwise fine-tuned Dense Retrieval | 0.40150 | N/A | 1606 |

## Table 2. Main Experimental Results

| Version | Method | Local Main | Local Alt | Kaggle Public |
| --- | --- | --- | --- | --- |
| v04 | Stacked lexical/dense | 0.68275 | N/A | 0.71578 |
| v21 | Metadata turn | 0.76375 | 0.75650 | 0.80259 |
| v24 | Cutoff and vote timing | 0.78975 | 0.79475 | 0.82485 |
| v30 | Top-5-trained reranking | 0.80725 | 0.80425 | 0.83160 |
| v33 | Reference phrase | 0.80950 | 0.80500 | 0.83170 |
| v379_early | Early hybrid | 0.85650 | 0.84500 | 0.84751 |
| v401_overlap | Overlap refinement | 0.85925 | 0.84750 | 0.84933 |
| v522_odds | Odds refinement | 0.86125 | 0.85125 | 0.85305 |
| v586_buyer | Buyer evidence | 0.86650 | 0.85650 | 0.85446 |
| v649_protected_origin | Protected origin | 0.86800 | 0.85900 | 0.85748 |
| v685_probability | Probability pilot | 0.87100 | 0.85625 | N/A |
| v788_disputed_seats | Disputed seats | 0.87500 | 0.86550 | 0.85678 |
| v808_without_density | Without density | 0.86825 | 0.85925 | N/A |
| v649_leaf384_mean | Long dual-head mean | 0.86800 | 0.86050 | 0.85970 |
| v649_mean_recalibrated | Scale recalibration | 0.86725 | 0.86050 | N/A |

## Table 3. Performance Improvement by Major Component

| Comparison | Change | Main | Alt | Public |
| --- | --- | --- | --- | --- |
| v18 to v21 | Joint metadata and retrieval changes | N/A | N/A | +0.06838 |
| Pre to post competition | 10 rounds | +.00325 | +.00425 | N/A |
| Post competition to v649 | Combined refinement | +.02750 | +.01825 | N/A |
| v649 to C157 mean | Dual-head cold support | +.00000 | +.00150 | +.00222 |

## Table 4. Ablation Study

| Route | Controlled comparison | New | Lost | Net |
| --- | --- | --- | --- | --- |
| Main | Pre-competition to Post-competition | 18 | 5 | 13 |
| Main | Post-competition to v649 final | 232 | 122 | 110 |
| Main | v649 final to Mean final | 14 | 14 | 0 |
| Alternate | Pre-competition to Post-competition | 27 | 10 | 17 |
| Alternate | Post-competition to v649 final | 228 | 155 | 73 |
| Alternate | v649 final to Mean final | 22 | 16 | 6 |
| Historical Main | v21 text-only to date features | N/A | N/A | +176 |
| Historical Main | v21 dates to full metadata | N/A | N/A | +25 |

## Table 5. Local Validation vs. Kaggle Public

| Version | Method | Local Main | Local Alt | Kaggle Public |
| --- | --- | --- | --- | --- |
| v04 | Stacked lexical/dense | 0.68275 | N/A | 0.71578 |
| v21 | Metadata turn | 0.76375 | 0.75650 | 0.80259 |
| v24 | Cutoff and vote timing | 0.78975 | 0.79475 | 0.82485 |
| v30 | Top-5-trained reranking | 0.80725 | 0.80425 | 0.83160 |
| v33 | Reference phrase | 0.80950 | 0.80500 | 0.83170 |
| v379_early | Early hybrid | 0.85650 | 0.84500 | 0.84751 |
| v401_overlap | Overlap refinement | 0.85925 | 0.84750 | 0.84933 |
| v522_odds | Odds refinement | 0.86125 | 0.85125 | 0.85305 |
| v586_buyer | Buyer evidence | 0.86650 | 0.85650 | 0.85446 |
| v649_protected_origin | Protected origin | 0.86800 | 0.85900 | 0.85748 |
| v788_disputed_seats | Disputed seats | 0.87500 | 0.86550 | 0.85678 |
| v649_leaf384_mean | Long dual-head mean | 0.86800 | 0.86050 | 0.85970 |

## Table 6. Computational Cost and Efficiency

| Run | Scope | Wall s | Peak MiB |
| --- | --- | --- | --- |
| BM25 | Local baseline | 95.563 | N/A |
| Catalog-only trainable Dense Retrieval | Local baseline | 79.986 | N/A |
| End-to-end listwise fine-tuned Dense Retrieval | Local baseline | 164.698 | N/A |
| C143 seller | Local GPU fitting | 402.6 | 1598 |
| C148 seller | Local GPU fitting | 123.6 | 1991 |

## Table 7. Failed but Informative Experiments

| Experiment | Finding | Local Main | Local Alt | Kaggle Public |
| --- | --- | --- | --- | --- |
| v38 | 31 outside-pool recoveries; slot replacement reduced oracle | N/A | N/A | N/A |
| v788 | Strong exposed local; weaker Public | 0.87500 | 0.86550 | 0.85678 |
| v685 | One historical route improved | 0.87100 | 0.85625 | N/A |
| C161 | Calibration did not add hits | 0.86725 | 0.86050 | N/A |

# Figure captions and sources

| Priority | Asset | English figure title and caption | Data and scope |
|---:|---|---|---|
| 1 | figure_01_framework | **Overall Framework of the Proposed Method.** Five reviews and catalog metadata enter four retrieval channels. A deduplicated pool of 300 products is ranked and adjusted by competition. A frozen v649 slate and a long-document dual-head mean yield ten distinct product IDs. | choice_fusion.py, official_649_market.py, leaf384_submission.py. Original scores are archived inputs to the final decision. |
| 2 | figure_02_stages | **Stage-Wise Local Recall@10.** Competition and subsequent refinement improve both reference conditions. The mean changes the Alternate score while retaining the Main score. | tables/stage_recall.csv. Same 4,000 products, two conditions. |
| 3 | figure_03_error_decomposition | **Final Misses Inside and Outside the Candidate Pool.** Most missed targets were already in the primary 300-item pool. | tables/stage_errors.csv. Historical Main and Alternate. |
| 4 | figure_04_reference | **Final Recall@10 by Reference Availability.** Queries with catalog items that have available references score higher in both routes. | tables/reference_groups.csv. Attested group contrast, no causal claim. |
| 5 | figure_05_rank_bins | **Ground-Truth Rank Distribution After Competition.** Validated ranks show how many targets remain near or below the selection boundary. | tables/rank_bins.csv. Outside denotes absent from the primary pool. |
| 6 | figure_06_milestones | **Local and Kaggle Public Recall@10 Across Milestones.** Recorded public gains and matched local scores are plotted using their distinct evaluation scopes. | tables/table_02.csv. Missing measurements are gaps, lines do not imply uniform version intervals. |

The final article should prioritize Figure 1 and either Figure 2 or Figure 3. SVG and PDF are both provided. Use `python report_materials/analysis_scripts/build_visuals.py` with NumPy and Matplotlib.
