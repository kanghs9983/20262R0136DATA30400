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
