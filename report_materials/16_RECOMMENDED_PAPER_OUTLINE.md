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
