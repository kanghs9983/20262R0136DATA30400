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
