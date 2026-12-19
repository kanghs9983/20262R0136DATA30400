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
