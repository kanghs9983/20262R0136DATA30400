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
