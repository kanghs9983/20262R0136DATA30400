# DATA304 retrieval milestones

The competition scores one hit when the product described by five reviews appears anywhere in the first ten predictions. Public scores below were reported by the submitter. Each local column uses the same 4,000 queries with a different reference-index configuration.

| Version | Change | Kaggle Public R@10 | Local Main R@10 | Local Alternate R@10 |
| --- | --- | ---: | ---: | ---: |
| v18 | Calibrated recovery at the cutoff | 0.73421 | — | — |
| v21 | Review metadata | 0.80259 | — | — |
| v25 | Graph over candidate products | 0.82858 | — | — |
| v30 | Candidate-set cross-encoder | 0.83160 | 0.80725 | 0.80425 |
| v33 | Indexed phrase and attribute matching | 0.83170 | 0.80950 | 0.80500 |
| v56 | Review consensus | 0.83180 | 0.80975 | 0.80550 |
| v68 | Candidates from indexed reference reviews | 0.83230 | 0.81025 | 0.80575 |
| v103 | Cross-encoder scoring for a boundary swap | **0.83261** | 0.82275 | 0.82150 |
| v131 | Qwen3-30B adapter verifies a challenger to v103 | — | 0.82575 | 0.82450 |
| v132 | Group-held-out nomination and one additional Qwen-verified swap | — | **0.82900** | 0.82450 |

v103 is the public champion. Its 19,858-row submission has SHA-256 `31b53ea6602e5a3ed40f9b60974d618724b707b320b97a445d57be54cc92c554`.

| Challenger against v103 | Main new / lost / net | Alternate new / lost / net |
| --- | ---: | ---: |
| v131 | 15 / 3 / +12 | 17 / 5 / +12 |
| v132 | 32 / 7 / +25 | 24 / 12 / +12 |

Against v131, v132 added 17 hits and lost 4 on Main. It added 7 and lost 7 on Alternate. The paired benchmark has been used for model development. Performance on independent queries and the Kaggle score of v132 remain unmeasured.

| Qwen boundary selection on the paired development benchmark | Main R@10 (new/lost vs v103) | Alternate R@10 (new/lost vs v103) |
| --- | ---: | ---: |
| v133, choose five boundary items jointly | .82800 (47/26) | .82575 (50/33) |
| v134, condition selection on predicted reference availability | .82900 (49/24) | .82800 (55/29) |
| v135, add one agreed exchange to v132 | .82925 (45/19) | .82650 (42/22) |

Using the same candidates and v134 estimator without Qwen gave .82800 and .82475. v135 recovered 13 and lost 12 relative to v132 on Main, and recovered 19 and lost 11 on Alternate. v132 still has fewer losses against v103 on both views.

### Candidate coverage beyond the Qwen shortlist

Adding v26 reference-retrieval candidates and the Qwen catalog retriever's top ten to the original fifteen candidates recovered 79 additional targets on Main and 78 on Alternate. The expanded union contained the true product for 88.575% and 88.225% of queries. On Main, 55 recoveries came only from reference retrieval, 21 only from catalog retrieval and 3 from both. On Alternate these counts were 47, 25 and 6. v137's one-swap policy reached .82800/.82475 and did not improve both views over v132.

| Depth per additional source in v139 | Average unique candidates (Main / Alternate) | Fraction containing the true product (Main / Alternate) |
| ---: | ---: | ---: |
| Top 20 from v103, v121 and Qwen retrieval | 40.7 / 40.6 | .90650 / .90500 |
| Top 50 from the same sources | 106.9 / 106.8 | .94175 / .94425 |

The first ten final predictions determine competition recall. These candidate sets show how much room remains for a better selector.

| Direct Qwen verification beyond the original 15 candidates | Main R@10 (new/lost vs v103) | Alternate R@10 (new/lost vs v103) |
| --- | ---: | ---: |
| v141, score every reference-only offer | .83000 (48/19) | .82450 (39/27) |
| v142, apply verified exchanges to v134's top ten | .82925 (54/28) | .82875 (63/34) |

v141 added 14 and lost 5 Main hits versus its same-candidate ablation, and added 13 and lost 10 on Alternate. v142 added 5 and lost 4 versus v134 on Main, and added 8 and lost 5 on Alternate. No independent or public score was measured for either model.
