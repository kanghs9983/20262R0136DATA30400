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
