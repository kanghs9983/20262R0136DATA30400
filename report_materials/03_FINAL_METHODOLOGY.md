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
