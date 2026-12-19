# 표 사용 가이드

Table 1–7에 CSV, Markdown, LaTeX 세 버전이 있다. LaTeX는 preamble에서 `\usepackage{booktabs,tabularx}`를 사용한다. 표 제목 번호는 논문에 자동 번호로 배치한다. Main/Alternate는 동일 상품의 두 평가 조건이며 *Local*은 4,000개 표본을 뜻한다. `N/A`는 확인 가능한 수치 없음 또는 비교 불가능을 뜻한다.

- Table 1 Official Baseline Comparison
- Table 2 Main Experimental Results
- Table 3 Performance Improvement by Major Component
- Table 4 Ablation Study
- Table 5 Local Validation vs. Kaggle Public
- Table 6 Computational Cost and Efficiency
- Table 7 Failed but Informative Experiments

Absolute Recall@10 변화 ×100 = percentage-point difference. 정확한 4,000 denominator가 같은 경우 Δ ×4,000 = net hits, 신규/손실 별도 기록. Public 분모 미확인으로 Public 차이의 hit 건수는 보고하지 않는다. `score_ledger.csv`는 전체 행의 평가 지표, `experiment_master.csv`는 버전·현상 수준의 통합 인덱스다.

Rows v04, v21 and v24 quote the earlier documented 4,000-query OOF/mixed routes (README.md around L135/L416/L469). These are historical results with different reference protocols from v649; use them as longitudinal observations. The Local lines in Figure 6 start after the early protocol changes.
