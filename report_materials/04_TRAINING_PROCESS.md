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
