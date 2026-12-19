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
