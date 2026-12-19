# Figure captions and sources

| Priority | Asset | English figure title and caption | Data and scope |
|---:|---|---|---|
| 1 | figure_01_framework | **Overall Framework of the Proposed Method.** Five reviews and catalog metadata enter four retrieval channels. A deduplicated pool of 300 products is ranked and adjusted by competition. A frozen v649 slate and a long-document dual-head mean yield ten distinct product IDs. | choice_fusion.py, official_649_market.py, leaf384_submission.py. Original scores are archived inputs to the final decision. |
| 2 | figure_02_stages | **Stage-Wise Local Recall@10.** Competition and subsequent refinement improve both reference conditions. The mean changes the Alternate score while retaining the Main score. | tables/stage_recall.csv. Same 4,000 products, two conditions. |
| 3 | figure_03_error_decomposition | **Final Misses Inside and Outside the Candidate Pool.** Most missed targets were already in the primary 300-item pool. | tables/stage_errors.csv. Historical Main and Alternate. |
| 4 | figure_04_reference | **Final Recall@10 by Reference Availability.** Queries with catalog items that have available references score higher in both routes. | tables/reference_groups.csv. Attested group contrast, no causal claim. |
| 5 | figure_05_rank_bins | **Ground-Truth Rank Distribution After Competition.** Validated ranks show how many targets remain near or below the selection boundary. | tables/rank_bins.csv. Outside denotes absent from the primary pool. |
| 6 | figure_06_milestones | **Local and Kaggle Public Recall@10 Across Milestones.** Recorded public gains and matched local scores are plotted using their distinct evaluation scopes. | tables/table_02.csv. Missing measurements are gaps, lines do not imply uniform version intervals. |

The final article should prioritize Figure 1 and either Figure 2 or Figure 3. SVG and PDF are both provided. Use `python report_materials/analysis_scripts/build_visuals.py` with NumPy and Matplotlib.
